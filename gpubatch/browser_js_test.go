//go:build js

package gpubatch

import (
	"context"
	"errors"
	"strings"
	"sync"
	"syscall/js"
	"testing"
	"time"

	wg "github.com/go-gfx/webgpu"

	"github.com/go-wasmcontainers/gpu/internal/adapter"
)

// fake is a navigator.gpu whose promises the test controls. It counts the
// requests it receives, and marks replay.js as installed.
type fake struct {
	mu          sync.Mutex
	adapterReqs []js.Value // resolvers of the requestAdapter promises left pending
	nAdapter    int
	nDevice     int
	devRejects  []js.Value // rejecters of the requestDevice promises left pending
}

func (f *fake) adapterCalls() int { f.mu.Lock(); defer f.mu.Unlock(); return f.nAdapter }
func (f *fake) deviceCalls() int  { f.mu.Lock(); defer f.mu.Unlock(); return f.nDevice }

// settleAdapter answers pending requestAdapter i with null (no adapter).
func (f *fake) settleAdapter(i int) {
	f.mu.Lock()
	r := f.adapterReqs[i]
	f.mu.Unlock()
	r.Invoke(js.Null())
}

// fakeGPU installs the fake. With autoAdapter, requestAdapter resolves at once
// with an adapter whose requestDevice does `device`: "hang" (never settles
// until the test ends) or "reject". Without it, requestAdapter stays pending
// until settleAdapter.
func fakeGPU(t *testing.T, autoAdapter bool, device string) *fake {
	t.Helper()
	g := js.Global()
	f := &fake{}
	prevNav := g.Get("navigator")
	prevReplay := g.Get("goWebGPUReplay")
	promise := g.Get("Promise")
	reqDevice := js.FuncOf(func(js.Value, []js.Value) any {
		f.mu.Lock()
		f.nDevice++
		f.mu.Unlock()
		if device == "reject" {
			return promise.Call("reject", g.Get("Error").New("fake requestDevice refused"))
		}
		return promise.New(js.FuncOf(func(_ js.Value, a []js.Value) any {
			f.mu.Lock()
			f.devRejects = append(f.devRejects, a[1])
			f.mu.Unlock()
			return nil
		}))
	})
	ad := g.Get("Object").New()
	ad.Set("requestDevice", reqDevice)
	reqAdapter := js.FuncOf(func(js.Value, []js.Value) any {
		f.mu.Lock()
		f.nAdapter++
		f.mu.Unlock()
		if autoAdapter {
			return promise.Call("resolve", ad)
		}
		return promise.New(js.FuncOf(func(_ js.Value, a []js.Value) any {
			f.mu.Lock()
			f.adapterReqs = append(f.adapterReqs, a[0])
			f.mu.Unlock()
			return nil
		}))
	})
	nav := g.Get("Object").New()
	gpu := g.Get("Object").New()
	gpu.Set("requestAdapter", reqAdapter)
	nav.Set("gpu", gpu)
	g.Get("Object").Call("defineProperty", g, "navigator", map[string]any{"value": nav, "configurable": true, "writable": true})
	g.Set("goWebGPUReplay", g.Get("Object").New())
	t.Cleanup(func() {
		// The browser settles whatever is left, then the shared gate must
		// recover: the next test starts from a free page.
		f.mu.Lock()
		for _, r := range f.devRejects {
			r.Invoke(g.Get("Error").New("fake: test over"))
		}
		f.mu.Unlock()
		waitGateFree(t)
		g.Get("Object").Call("defineProperty", g, "navigator", map[string]any{"value": prevNav, "configurable": true, "writable": true})
		g.Set("goWebGPUReplay", prevReplay)
		reqAdapter.Release()
		reqDevice.Release()
	})
	return f
}

// waitGateFree waits until the page's gate has no outstanding request.
func waitGateFree(t *testing.T) {
	t.Helper()
	for i := 0; i < 500; i++ {
		_, err := adapter.Acquire(context.Background(), adapter.Default, func(func(string)) (int, error) { return 0, nil }, nil)
		if err == nil {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("the gate never recovered")
}

// TestOpenStallIsBoundedAndNeverOverlaps (gpu#108): a requestAdapter that
// never settles is an error from Open naming it, within RequestTimeout; the
// next Open fails at once (adapter.ErrWedged) without sending a second
// requestAdapter beside the pending one; once the browser settles it, the next
// Open requests again.
func TestOpenStallIsBoundedAndNeverOverlaps(t *testing.T) {
	f := fakeGPU(t, false, "")
	b := Browser{RequestTimeout: 300 * time.Millisecond}

	t0 := time.Now()
	dev, err := b.Open(1 << 20)
	if err == nil || dev != nil || !strings.Contains(err.Error(), "requestAdapter") {
		t.Fatalf("Open with a stalled requestAdapter: %v, %v; want a nil device and an error naming requestAdapter", dev, err)
	}
	if d := time.Since(t0); d > 5*time.Second {
		t.Fatalf("Open took %v, want about the RequestTimeout", d)
	}
	if f.adapterCalls() != 1 {
		t.Fatalf("requestAdapter called %d times, want 1", f.adapterCalls())
	}

	t0 = time.Now()
	dev, err = b.Open(1 << 20)
	if !errors.Is(err, adapter.ErrWedged) || dev != nil {
		t.Fatalf("second Open: %v, %v; want a nil device and adapter.ErrWedged", dev, err)
	}
	if time.Since(t0) > time.Second {
		t.Fatalf("second Open took %v: it must fail at once", time.Since(t0))
	}
	if f.adapterCalls() != 1 {
		t.Fatalf("requestAdapter called %d times while the first was pending, want 1: overlap", f.adapterCalls())
	}

	f.settleAdapter(0) // the browser answers the first one (no adapter)
	deadline := time.Now().Add(5 * time.Second)
	for {
		go settleLater(f, 1) // answers the request the next Open sends
		_, err = b.Open(1 << 20)
		if errors.Is(err, wg.ErrNoAdapter) || time.Now().After(deadline) {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if !errors.Is(err, wg.ErrNoAdapter) {
		t.Fatalf("Open after the browser settled: err = %v, want ErrNoAdapter", err)
	}
	if f.adapterCalls() != 2 {
		t.Fatalf("requestAdapter called %d times, want 2", f.adapterCalls())
	}
}

// TestOpenRequestDeviceStall: a requestDevice that never settles is the same
// bounded error, naming requestDevice, with a nil device, and wedges the gate.
func TestOpenRequestDeviceStall(t *testing.T) {
	f := fakeGPU(t, true, "hang")
	b := Browser{RequestTimeout: 300 * time.Millisecond}
	dev, err := b.Open(1 << 20)
	if err == nil || dev != nil || !strings.Contains(err.Error(), "requestDevice") {
		t.Fatalf("Open with a stalled requestDevice: %v, %v; want a nil device and an error naming requestDevice", dev, err)
	}
	dev, err = b.Open(1 << 20)
	if !errors.Is(err, adapter.ErrWedged) || dev != nil {
		t.Fatalf("second Open: %v, %v; want a nil device and adapter.ErrWedged", dev, err)
	}
	if f.adapterCalls() != 1 || f.deviceCalls() != 1 {
		t.Fatalf("requests: %d adapter, %d device; want 1 and 1 (no overlap)", f.adapterCalls(), f.deviceCalls())
	}
}

// TestOpenRequestDeviceRejected: the browser refuses the device. Open returns
// the error and a nil Device (never a half-built one that panics later), and
// the gate is free for the next Open.
func TestOpenRequestDeviceRejected(t *testing.T) {
	f := fakeGPU(t, true, "reject")
	b := Browser{RequestTimeout: 2 * time.Second}
	for i := 1; i <= 2; i++ {
		dev, err := b.Open(1 << 20)
		if err == nil || dev != nil || !strings.Contains(err.Error(), "fake requestDevice refused") {
			t.Fatalf("Open %d: %v, %v; want a nil device and the browser's refusal", i, dev, err)
		}
		if errors.Is(err, adapter.ErrWedged) {
			t.Fatalf("Open %d: a refusal is not a wedge: %v", i, err)
		}
	}
	if f.deviceCalls() != 2 {
		t.Fatalf("requestDevice called %d times, want 2 (one per Open)", f.deviceCalls())
	}
}

// TestDrainErrorPath: Drain returns the probe's acquisition error (after its
// retries) and keeps no probe device.
func TestDrainErrorPath(t *testing.T) {
	fakeGPU(t, true, "reject")
	err := Browser{}.Drain(400 * time.Millisecond)
	if err == nil || !strings.Contains(err.Error(), "drain probe") || !strings.Contains(err.Error(), "fake requestDevice refused") {
		t.Fatalf("Drain: err = %v, want the drain probe's refusal", err)
	}
	if drainProbe.dev != nil {
		t.Fatal("a failed probe left a device behind")
	}
}

// TestDrainNoAdapter: the browser answers requestAdapter with null. The drain
// probe returns that error (ErrNoAdapter) and never goes on to requestDevice on
// a nil adapter (the err check in the drain closure).
func TestDrainNoAdapter(t *testing.T) {
	f := fakeGPU(t, false, "")
	stop := make(chan struct{})
	done := make(chan struct{})
	go func() { // answer every requestAdapter with null as it arrives
		defer close(done)
		for i := 0; ; {
			select {
			case <-stop:
				return
			default:
			}
			f.mu.Lock()
			have := len(f.adapterReqs) > i
			f.mu.Unlock()
			if have {
				f.settleAdapter(i)
				i++
			} else {
				time.Sleep(5 * time.Millisecond)
			}
		}
	}()
	err := Browser{}.Drain(400 * time.Millisecond)
	close(stop)
	<-done
	if !errors.Is(err, wg.ErrNoAdapter) || !strings.Contains(err.Error(), "drain probe") {
		t.Fatalf("Drain: err = %v, want the drain probe's ErrNoAdapter", err)
	}
	if f.deviceCalls() != 0 {
		t.Fatalf("requestDevice called %d times without an adapter", f.deviceCalls())
	}
	if drainProbe.dev != nil {
		t.Fatal("a failed probe left a device behind")
	}
}

// TestDrainStall: a probe whose requestDevice never settles ends with the
// Drain timeout and an error naming it, not a hang.
func TestDrainStall(t *testing.T) {
	fakeGPU(t, true, "hang")
	t0 := time.Now()
	err := Browser{}.Drain(300 * time.Millisecond)
	if err == nil || !strings.Contains(err.Error(), "requestDevice") {
		t.Fatalf("Drain: err = %v, want an error naming requestDevice", err)
	}
	if time.Since(t0) > 5*time.Second {
		t.Fatalf("Drain took %v", time.Since(t0))
	}
}

// settleLater settles requestAdapter i as soon as it exists.
func settleLater(f *fake, i int) {
	for k := 0; k < 500; k++ {
		f.mu.Lock()
		have := len(f.adapterReqs) > i
		f.mu.Unlock()
		if have {
			f.settleAdapter(i)
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
}
