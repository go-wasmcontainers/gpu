package gpubatch

import "github.com/go-wasmcontainers/gpu/internal/adapter"

// ErrWedged is returned (wrapped, test it with errors.Is) by Browser.Open and
// by the browser drain probe once an earlier requestAdapter or requestDevice
// of the page was abandoned at its deadline and has still not settled. The
// browser owns that request: the page has no GPU until it reloads, so the
// engine should stop asking and report it, not retry (gpu#108).
var ErrWedged = adapter.ErrWedged

// ErrWaitTimeout is returned (wrapped, test it with errors.Is) by Browser.Open
// and by the browser drain probe when the call's own deadline ended while it
// waited behind an earlier request that no caller has abandoned. That request
// may be healthy and settle shortly, so this is not a wedge: retry later.
// ErrWedged is the abandoned-and-unsettled case only.
var ErrWaitTimeout = adapter.ErrWaitTimeout
