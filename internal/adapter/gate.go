package adapter

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"time"
)

// DefaultTimeout bounds how long a caller waits for one adapter+device
// acquisition, and for the gate while an earlier one is outstanding.
const DefaultTimeout = 30 * time.Second

// Gate serialises the browser's requestAdapter / requestDevice calls of this
// page (gpu#108). On Chromium 156 with SwiftShader, a requestAdapter issued
// while another request of the page is still pending can stay pending for
// ever; the drain probe (after a sanction) and the next container's Open did
// exactly that.
//
// Two rules, both from the review of gpu#119:
//
//   - A wait is bounded: Acquire returns an error naming the request that did
//     not settle, it never blocks for ever.
//   - The slot is released when the BROWSER request settles, not when the
//     caller stops waiting. A timed-out go-gfx/webgpu await leaves the JS
//     promise pending (js_js.go: the goroutine only drains the channel), so
//     releasing at the timeout would overlap a pending request, which is the
//     bug. A later acquirer therefore waits (bounded by its own context) for
//     the outstanding request, then fails with an error saying so; it never
//     starts a second request beside it.
//
// A request that a caller gave up on and that is still outstanding WEDGES the
// gate: later acquirers fail at once with ErrWedged (not after their own
// timeout each) until the browser settles it. If it never does, the page has
// no GPU until it reloads.
type Gate struct {
	slot chan struct{}

	mu     sync.Mutex
	stage  string // the request in flight ("" when none)
	busy   bool   // a request holds the slot
	gen    uint64 // identifies the holder: bumped at each acquisition
	wedged bool   // ... and a caller gave up on it
}

// ErrWedged is wrapped by every Acquire error caused by an earlier browser
// request that a caller abandoned at its deadline and that is still unsettled
// (a waiter merely timing out behind a live holder gets ErrWaitTimeout). Test it with
// errors.Is: the engine can then stop retrying and report "no GPU until the
// page reloads". The gate recovers by itself if the browser settles it late.
var ErrWedged = errors.New("adapter: an earlier browser GPU request has not settled, not overlapping it")

// afterAbandon is a test seam: nil in production, it runs in Acquire between
// the caller giving up on its request and the gate being marked wedged, the
// window in which the request may settle and a later holder take the slot.
var afterAbandon func()

// ErrWaitTimeout is wrapped by the Acquire error of a caller whose own context
// ended while it waited behind an earlier request that no caller has given up
// on: the holder may be perfectly healthy, so this is not a wedge. Retry later.
// ErrWedged is reserved for a request that was abandoned and has not settled.
var ErrWaitTimeout = errors.New("adapter: timed out waiting for an earlier browser GPU request")

func (g *Gate) wedgedStage() (string, bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.stage, g.wedged
}

// NewGate returns an empty gate.
func NewGate() *Gate { return &Gate{slot: make(chan struct{}, 1)} }

// Default is the page's gate: every request of this module goes through it.
var Default = NewGate()

func (g *Gate) setStage(s string) {
	g.mu.Lock()
	g.stage = s
	g.mu.Unlock()
}

// Acquire runs fn, the request(s) of one acquisition, with the gate held.
// fn must not take a context that ends early: the browser cannot cancel a
// promise, so fn runs to the settle of its requests, in its own goroutine,
// and calls stage("requestAdapter"), stage("requestDevice") as it goes. The
// gate is released when fn returns (idempotently), whether or not the caller
// is still waiting.
//
// ctx bounds the caller: it limits the wait for the gate and the wait for fn.
// A ctx that has ended when Acquire is called returns "context ended before the
// request started" (wrapping its error, neither ErrWaitTimeout nor ErrWedged)
// and starts no request; the same holds when it ends while the gate is free
// (checked again after the select, which picks at random among ready cases).
// Exceptions, stated exactly:
//   - A wedged gate seen on entry answers ErrWedged first, with no ctx error.
//     A holder abandoned DURING the wait gives ErrWedged WITH the ctx error.
//   - The slot is held for an instant by an ended caller's own probe (below),
//     so another ended caller can find the gate busy in that instant and get
//     ErrWaitTimeout although no request ever started: a mislabel, harmless
//     (both mean "retry later") and not worth a lock across the select.
//   - A waiter whose holder settles just as its ctx ends gets "context ended
//     before the request started", not ErrWaitTimeout: it did wait, but the
//     gate was free when it was counted out.
//
// If fn returns after the caller gave up, its value is passed to discard (to
// destroy a device nobody will use).
func Acquire[T any](ctx context.Context, g *Gate, fn func(stage func(string)) (T, error), discard func(T)) (T, error) {
	var zero T
	if s, w := g.wedgedStage(); w {
		return zero, fmt.Errorf("%w (%s)", ErrWedged, s)
	}
	// A context that already ended is the caller's own: nobody was waited for,
	// so this is neither ErrWaitTimeout nor a request started. Deciding it here
	// keeps the select below from choosing at random on a free gate.
	errEnded := func() error {
		return fmt.Errorf("adapter: context ended before the request started: %w", ctx.Err())
	}
	if ctx.Err() != nil {
		return zero, errEnded()
	}
	select {
	case g.slot <- struct{}{}:
		// The context may have ended between the check above and now, and
		// select picks at random among ready cases: do not start a request
		// for a caller who is already gone.
		if ctx.Err() != nil {
			<-g.slot
			return zero, errEnded()
		}
	case <-ctx.Done():
		// The gate may be free all the same (select chose at random): then
		// no request is started for a caller that is gone, and this is
		// not ErrWaitTimeout (see the list above Acquire for the races).
		select {
		case g.slot <- struct{}{}:
			<-g.slot
			return zero, errEnded()
		default:
		}
		// The holder is within its own deadline, or it was abandoned between
		// our first check and now: re-read, so ErrWedged is only ever said of
		// a request a caller really gave up on.
		s, w := g.wedgedStage() // one lock: stage and wedged agree
		if w {
			return zero, fmt.Errorf("%w (%s): %w", ErrWedged, s, ctx.Err())
		}
		if s != "" {
			return zero, fmt.Errorf("%w (%s): %w", ErrWaitTimeout, s, ctx.Err())
		}
		return zero, fmt.Errorf("%w (an earlier adapter/device request): %w", ErrWaitTimeout, ctx.Err())
	}
	g.mu.Lock()
	g.busy = true
	g.gen++
	mine := g.gen
	g.mu.Unlock()
	var (
		once    sync.Once
		release = func() {
			once.Do(func() {
				g.mu.Lock()
				g.stage, g.busy, g.wedged = "", false, false
				g.mu.Unlock()
				<-g.slot
			})
		}
		own       atomic.Value // this request's last stage (a string)
		mu        sync.Mutex
		abandoned bool
		ch        = make(chan struct {
			v   T
			err error
		}, 1)
	)
	go func() {
		defer release()
		v, err := fn(func(s string) { own.Store(s); g.setStage(s) })
		release() // settled: the next request may go
		mu.Lock()
		defer mu.Unlock()
		if abandoned {
			if err == nil && discard != nil {
				discard(v)
			}
			return
		}
		ch <- struct {
			v   T
			err error
		}{v, err}
	}()
	select {
	case r := <-ch:
		return r.v, r.err
	case <-ctx.Done():
		mu.Lock()
		select {
		case r := <-ch: // it settled at the same moment: use it
			mu.Unlock()
			return r.v, r.err
		default:
		}
		abandoned = true
		mu.Unlock()
		if afterAbandon != nil {
			afterAbandon()
		}
		g.mu.Lock()
		// Still OUR request outstanding (same holder, not a later one that
		// took the slot after ours settled): wedge, atomically with release.
		if g.busy && g.gen == mine {
			g.wedged = true
		}
		g.mu.Unlock()
		// The error names OUR stage, never g.stage, which may by now be a
		// later holder's.
		s, _ := own.Load().(string)
		if s == "" {
			s = "adapter/device request"
		}
		return zero, fmt.Errorf("%s did not settle: %w", s, ctx.Err())
	}
}
