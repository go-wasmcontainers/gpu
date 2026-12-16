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
// by its own context, and fails with ErrWedged without starting a request.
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
	if !errors.Is(err, ErrWedged) || !errors.Is(err, context.DeadlineExceeded) || !strings.Contains(err.Error(), "requestDevice") {
		t.Fatalf("err = %v, want ErrWedged + DeadlineExceeded naming requestDevice", err)
	}
	if started.Load() != 0 {
		t.Fatal("a request started beside the outstanding one")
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
