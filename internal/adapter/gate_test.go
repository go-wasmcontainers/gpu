package adapter

import (
	"context"
	"errors"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func short(t *testing.T) context.Context {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	t.Cleanup(cancel)
	return ctx
}

// TestAcquireNeverSettlingIsBounded: a request that never settles gives the
// caller an error naming it, not a hang; a second acquirer neither starts a
// request beside the pending one nor hangs; once the browser settles, the
// gate works again and the late device is discarded.
func TestAcquireNeverSettlingIsBounded(t *testing.T) {
	g := NewGate()
	settle := make(chan struct{})
	var running, maxRunning, started atomic.Int32
	enter := func() {
		started.Add(1)
		n := running.Add(1)
		for {
			m := maxRunning.Load()
			if n <= m || maxRunning.CompareAndSwap(m, n) {
				break
			}
		}
	}
	var discarded atomic.Int32
	hung := func(stage func(string)) (int, error) {
		enter()
		defer running.Add(-1)
		stage("requestAdapter")
		<-settle
		return 7, nil
	}
	_, err := Acquire(short(t), g, hung, func(int) { discarded.Add(1) })
	if err == nil || !strings.Contains(err.Error(), "requestAdapter") || !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("first Acquire: err = %v, want a deadline error naming requestAdapter", err)
	}
	second := func(stage func(string)) (int, error) { enter(); return 1, nil }
	t0 := time.Now()
	// It must fail at once: the 2 s backstop only turns a missing fast path
	// into a wrong answer (DeadlineExceeded, not ErrWedged) instead of a hang.
	bctx, bcancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer bcancel()
	_, err = Acquire(bctx, g, second, nil)
	if !errors.Is(err, ErrWedged) || !strings.Contains(err.Error(), "requestAdapter") {
		t.Fatalf("second Acquire: err = %v, want ErrWedged naming the pending request", err)
	}
	if time.Since(t0) > 50*time.Millisecond {
		t.Fatalf("second Acquire took %v, want fail-fast", time.Since(t0))
	}
	if started.Load() != 1 {
		t.Fatalf("%d requests started, want 1: the second one overlapped the pending request", started.Load())
	}
	close(settle)
	var v int
	for i := 0; i < 200; i++ { // the settle is asynchronous: wait for the gate to recover
		if v, err = Acquire(context.Background(), g, second, nil); !errors.Is(err, ErrWedged) {
			break
		}
		time.Sleep(5 * time.Millisecond)
	}
	if err != nil || v != 1 {
		t.Fatalf("after the browser settled: %v, %v", v, err)
	}
	for i := 0; i < 100 && discarded.Load() == 0; i++ {
		time.Sleep(10 * time.Millisecond)
	}
	if discarded.Load() != 1 {
		t.Fatalf("late value discarded %d times, want 1", discarded.Load())
	}
	if maxRunning.Load() != 1 {
		t.Fatalf("max concurrent requests = %d, want 1", maxRunning.Load())
	}
}

// TestWaiterTimesOutOnAnOutstandingRequest: a request still inside its own
// caller's deadline is not a wedge yet; a second acquirer waits for it, bounded
// by its own context, and fails with ErrWaitTimeout (not ErrWedged) without
// starting a request.
func TestWaiterTimesOutOnAnOutstandingRequest(t *testing.T) {
	g := NewGate()
	settle := make(chan struct{})
	defer close(settle)
	go func() {
		_, _ = Acquire(context.Background(), g, func(stage func(string)) (int, error) {
			stage("requestDevice")
			<-settle
			return 0, nil
		}, nil)
	}()
	for i := 0; i < 200 && g.pending() == ""; i++ {
		time.Sleep(5 * time.Millisecond)
	}
	var started atomic.Int32
	_, err := Acquire(short(t), g, func(func(string)) (int, error) { started.Add(1); return 0, nil }, nil)
	if !errors.Is(err, ErrWaitTimeout) || errors.Is(err, ErrWedged) || !errors.Is(err, context.DeadlineExceeded) || !strings.Contains(err.Error(), "requestDevice") {
		t.Fatalf("err = %v, want ErrWaitTimeout (not ErrWedged) + DeadlineExceeded naming requestDevice", err)
	}
	if started.Load() != 0 {
		t.Fatal("a request started beside the outstanding one")
	}
}

// TestWaiterOutlastsAnAbandonedHolder: a waiter already blocked on the slot when
// the holder's caller gives up gets ErrWedged at its own timeout, not
// ErrWaitTimeout: the request it waited behind is abandoned for good.
func TestWaiterOutlastsAnAbandonedHolder(t *testing.T) {
	g := NewGate()
	settle := make(chan struct{})
	defer close(settle)
	go func() { // A: abandoned at 100 ms, never settles
		_, _ = Acquire(short(t), g, func(stage func(string)) (int, error) {
			stage("requestAdapter")
			<-settle
			return 0, nil
		}, nil)
	}()
	for i := 0; i < 200 && g.pending() == ""; i++ {
		time.Sleep(5 * time.Millisecond)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 400*time.Millisecond)
	defer cancel()
	_, err := Acquire(ctx, g, func(func(string)) (int, error) { return 0, nil }, nil)
	if !errors.Is(err, ErrWedged) || errors.Is(err, ErrWaitTimeout) {
		t.Fatalf("waiter behind an abandoned holder: %v, want ErrWedged, not ErrWaitTimeout", err)
	}
}

// TestLateAbandonerDoesNotWedgeALaterHolder: request A's caller gives up, and A
// settles (browser answers) before the gate is marked; a healthy request B then
// takes the slot. The abandoner must not mark B's slot wedged (gpu#108 review):
// B is within its own deadline, and a waiter behind B must get the waiter
// timeout, not ErrWedged.
func TestLateAbandonerDoesNotWedgeALaterHolder(t *testing.T) {
	g := NewGate()
	settleA := make(chan struct{})
	releaseB := make(chan struct{})
	bIn := make(chan struct{})
	afterAbandon = func() {
		close(settleA) // the browser answers A in the window
		for i := 0; i < 400; i++ {
			g.mu.Lock()
			free := !g.busy
			g.mu.Unlock()
			if free {
				break
			}
			time.Sleep(5 * time.Millisecond)
		}
		go func() {
			_, _ = Acquire(context.Background(), g, func(stage func(string)) (int, error) {
				stage("requestDevice")
				close(bIn)
				<-releaseB
				return 0, nil
			}, nil)
		}()
		<-bIn
	}
	defer func() { afterAbandon = nil; close(releaseB) }()

	_, err := Acquire(short(t), g, func(stage func(string)) (int, error) {
		stage("requestAdapter")
		<-settleA
		return 1, nil
	}, nil)
	if err == nil {
		t.Fatal("A: want the deadline error")
	}
	// A's own error names A's stage, not the later holder B's.
	if !strings.Contains(err.Error(), "requestAdapter") || strings.Contains(err.Error(), "requestDevice") {
		t.Fatalf("A's error = %v, want it to name requestAdapter (its own stage), not B's requestDevice", err)
	}
	if s, w := g.wedgedStage(); w {
		t.Fatalf("gate wedged on %q while the healthy request B is in flight", s)
	}
	_, err = Acquire(short(t), g, func(func(string)) (int, error) { return 0, nil }, nil)
	if errors.Is(err, ErrWedged) || !errors.Is(err, ErrWaitTimeout) {
		t.Fatalf("waiter behind a healthy holder: %v, want ErrWaitTimeout, not ErrWedged", err)
	}
}

// pending is the stage of the request in flight, "" if none (tests only).
func (g *Gate) pending() string {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.stage
}

// TestEndedContextOnAFreeGate: a context that ended before Acquire is called
// is the caller's own. Nobody was waited for, so the error is neither
// ErrWaitTimeout nor ErrWedged, no request starts, and the gate stays free. It
// used to depend on a random select between the free slot and ctx.Done.
func TestEndedContextOnAFreeGate(t *testing.T) {
	g := NewGate()
	for i := 0; i < 100; i++ {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		var started atomic.Int32
		_, err := Acquire(ctx, g, func(func(string)) (int, error) { started.Add(1); return 0, nil }, nil)
		if !errors.Is(err, context.Canceled) || errors.Is(err, ErrWaitTimeout) || errors.Is(err, ErrWedged) {
			t.Fatalf("iteration %d: err = %v, want context.Canceled only", i, err)
		}
		if started.Load() != 0 {
			t.Fatalf("iteration %d: a request started on an ended context", i)
		}
	}
	if v, err := Acquire(context.Background(), g, func(func(string)) (int, error) { return 7, nil }, nil); err != nil || v != 7 {
		t.Fatalf("gate after the ended contexts: %v, %v", v, err)
	}
}

// endsAfterFirstCheck is a context that reports no error to the first Err
// call (Acquire's upfront check) and is ended from then on, with Done closed:
// the context that ends between that check and the select, made deterministic.
type endsAfterFirstCheck struct {
	context.Context
	calls atomic.Int32
	done  chan struct{}
}

func (c *endsAfterFirstCheck) Done() <-chan struct{} { return c.done }
func (c *endsAfterFirstCheck) Err() error {
	if c.calls.Add(1) == 1 {
		return nil
	}
	return context.Canceled
}

// TestContextEndingAfterTheUpfrontCheck: on a free gate the select sees both
// the slot and Done ready and picks at random; whichever it picks, no request
// starts and the error is the context's, not ErrWaitTimeout.
func TestContextEndingAfterTheUpfrontCheck(t *testing.T) {
	g := NewGate()
	for i := 0; i < 200; i++ {
		ctx := &endsAfterFirstCheck{Context: context.Background(), done: make(chan struct{})}
		close(ctx.done)
		var started atomic.Int32
		_, err := Acquire(ctx, g, func(func(string)) (int, error) { started.Add(1); return 0, nil }, nil)
		if !errors.Is(err, context.Canceled) || errors.Is(err, ErrWaitTimeout) || errors.Is(err, ErrWedged) {
			t.Fatalf("iteration %d: err = %v, want context.Canceled only", i, err)
		}
		if started.Load() != 0 {
			t.Fatalf("iteration %d: a request started for a caller already gone", i)
		}
	}
	if v, err := Acquire(context.Background(), g, func(func(string)) (int, error) { return 7, nil }, nil); err != nil || v != 7 {
		t.Fatalf("gate after the ended contexts: %v, %v", v, err)
	}
}

// TestAcquireSerialises: concurrent acquirers never run two requests at once.
func TestAcquireSerialises(t *testing.T) {
	g := NewGate()
	var running, maxRunning atomic.Int32
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, err := Acquire(context.Background(), g, func(func(string)) (int, error) {
				n := running.Add(1)
				for {
					m := maxRunning.Load()
					if n <= m || maxRunning.CompareAndSwap(m, n) {
						break
					}
				}
				time.Sleep(5 * time.Millisecond)
				running.Add(-1)
				return 0, nil
			}, nil)
			if err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	if maxRunning.Load() != 1 {
		t.Fatalf("max concurrent = %d, want 1", maxRunning.Load())
	}
}

// TestAcquireErrorPassesThrough: fn's error is the caller's, and frees the gate.
func TestAcquireErrorPassesThrough(t *testing.T) {
	g := NewGate()
	want := errors.New("no adapter")
	_, err := Acquire(context.Background(), g, func(func(string)) (int, error) { return 0, want }, nil)
	if !errors.Is(err, want) {
		t.Fatalf("err = %v", err)
	}
	if _, err := Acquire(short(t), g, func(func(string)) (int, error) { return 1, nil }, nil); err != nil {
		t.Fatalf("gate stuck after an error: %v", err)
	}
}
