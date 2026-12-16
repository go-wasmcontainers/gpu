package gpubatch

import "context"

// adapterGate serialises the browser's adapter and device requests (Open and
// the drain probe): on Chromium 156 with SwiftShader, a requestAdapter issued
// while another page request is still pending never settles (gpu#108), and the
// drain probe runs while the next container opens its device. One request at
// a time, each held until its device is returned.
var adapterGate = make(chan struct{}, 1)

// acquireAdapter waits for the gate or for ctx; release must be called once.
func acquireAdapter(ctx context.Context) (release func(), err error) {
	select {
	case adapterGate <- struct{}{}:
		return func() { <-adapterGate }, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}
