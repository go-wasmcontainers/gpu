//go:build e2e

package e2e

import (
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/mxschmitt/playwright-go"

	"github.com/go-wasmcontainers/engine/runtime/browser"
)

type engineCase struct {
	Name   string   `json:"name"`
	Module string   `json:"module"`
	Args   []string `json:"args"`
	GPU    bool     `json:"gpu"`
	// GPUMemory is run --gpu-memory in bytes.
	GPUMemory int64 `json:"gpuMemory,omitempty"`
	// Models are mounted read-only at /models (see enginetest).
	Models []engineModel `json:"models,omitempty"`
	// Parallel starts the container without waiting for it to end before the
	// next case starts; DelayMs waits that long before starting it.
	Parallel bool `json:"parallel,omitempty"`
	DelayMs  int  `json:"delayMs,omitempty"`
}

// gpuStats is gpubatch.Stats as the worker reports it (durations in ns).
type gpuStats struct {
	Submits, Sanctions, Drains      int64
	MaxSubmit, MaxStream, MaxCreate int64
	MaxWait                         int64
	MaxInvocations                  uint64
	MaxDispatchInvocations          uint64
	// Layer 4: submits cut by the loop budget, WGSL modules parsed and
	// rewritten, rewrites the browser refused, and the time spent.
	Truncations, LoopModules, LoopRewritten, LoopRefused int64
	LoopSpent                                            int64
}

func (s gpuStats) String() string {
	ms := func(ns int64) string { return strconv.FormatFloat(float64(ns)/1e6, 'f', 1, 64) + " ms" }
	return fmt.Sprintf("%d submits, %d sanctions (%d loop-budget truncations), %d drains; max submit %s (stream-only %s, with creations %s), max wait for a turn %s, max stream %d invocations, max dispatch %d invocations; loop budget: %d modules, %d rewritten, %d refused after the rewrite, %s in the rewriter",
		s.Submits, s.Sanctions, s.Truncations, s.Drains, ms(s.MaxSubmit), ms(s.MaxStream), ms(s.MaxCreate), ms(s.MaxWait), s.MaxInvocations, s.MaxDispatchInvocations,
		s.LoopModules, s.LoopRewritten, s.LoopRefused, ms(s.LoopSpent))
}

type engineModel struct {
	Name   string `json:"name"`
	URL    string `json:"url"`
	Size   int64  `json:"size"`
	SHA256 string `json:"sha256"`
}

type engineReport struct {
	Adapter struct {
		Vendor, Architecture string
		Fallback             bool
	} `json:"adapter"`
	Results []struct {
		Name   string  `json:"name"`
		Exit   int     `json:"exit"`
		Stdout string  `json:"stdout"`
		Stderr string  `json:"stderr"`
		Error  string  `json:"error"`
		Ms     float64 `json:"ms"`
		// Events are the host modules' reports (a gpu sanction).
		Events []string `json:"events"`
	} `json:"results"`
	GPU                gpuStats `json:"gpu"`
	AdapterError       string   `json:"adapterError"`
	Error              string   `json:"error"`
	ConfiguredSurfaces int64    `json:"configuredSurfaces"`
}

// enginePage plays the dashboard's part for surfaces: it draws each frame
// into a canvas, samples it, closes the bitmap and acknowledges it.
const enginePage = `<!doctype html><meta charset=utf-8><title>engine e2e</title>
<canvas id=c width=320 height=240></canvas><script>
const w = new Worker("engine.js" + location.search);
// The 2D context only on the first frame: compute-only runs never draw, and
// an engine without canvas 2D (go-webengine) can still run them.
let g2;
const ctx2d = () => g2 || (g2 = document.getElementById("c").getContext("2d", {willReadFrequently: true}));
window.__surfaces = {events: [], frames: []};
// The stall deadline: a step (the startup, a case or its delay, the final
// report) started and not ended within ?stall= milliseconds fails the run as
// "stalled: <step>" (a hung case used to cost the test's whole 10 minutes with
// no name on it: gpu#108). The default is 3 minutes: it must stay above a
// container's own Timeout (2 minutes, internal/cmd/enginetest/main_js.go), so
// the engine's verdict is never pre-empted, and below the 10 minute waits of
// Go and Playwright, so a hang is named before they give up. A test that knows
// its cases are short passes a smaller bound; stall=0 turns it off (the LLM
// pages, whose model fetch and sha256 add to a case).
// Steps are keyed by the worker's unique id, not by name.
const stallParam = new URLSearchParams(location.search).get("stall");
const stallMs = stallParam === null ? 180000 : Number(stallParam);
const open = {startup: {name: "startup", t: performance.now()}};
if (stallMs > 0) setInterval(() => {
  if (window.__report !== undefined) return;
  for (const id in open) if (performance.now() - open[id].t > stallMs) {
    window.__stalled = true;
    window.__report = JSON.stringify({error: "stalled: " + open[id].name});
    return;
  }
}, 250);
w.onmessage = (e) => {
  const d = e.data;
  // The surfaces the page saw travel in the report too, for the lanes that read
  // only the report (Firefox: TestSurfaceFrames). A stall already reported is
  // not overwritten by a report that arrives after it.
  if (typeof d === "string") {
    if (window.__stalled) return;
    try { const r = JSON.parse(d); r.surfaces = window.__surfaces; window.__report = JSON.stringify(r); } catch (_) { window.__report = d; }
    return;
  }
  if (d && d.log) { console.log("engine worker: " + d.log); return; }
  if (d && d.t === "progress") {
    // One line per case start and end, which the Go side logs as it arrives.
    console.log("progress " + JSON.stringify(d));
    if (d.ev === "start") open[d.id] = {name: d.case, t: performance.now()}; else delete open[d.id];
    return;
  }
  if (d && d.fail) { if (window.__report === undefined) window.__report = JSON.stringify({error: d.fail}); return; }
  if (d.t === "surface") { window.__surfaces.events.push({op: d.op, surface: d.surface, container: d.container, width: d.width, height: d.height, capture: d.capture}); return; }
  if (d.t === "frame") {
    const recv = performance.now(); // before the page's own work on the frame
    // Acknowledged on receipt, before the page reads the frame's pixels (slow on
    // a CI runner): the pacer must not wait on the test page's own work.
    w.postMessage({t: "frame-ack", surface: d.surface, seq: d.seq});
    const g = ctx2d();
    g.drawImage(d.bitmap, 0, 0);
    const px = (x, y) => Array.from(g.getImageData(x, y, 1, 1).data);
    const all = g.getImageData(0, 0, d.width, d.height).data;
    let sum = 0;
    for (let i = 0; i < all.length; i += 7) sum = (sum + all[i] * (i % 251)) >>> 0;
    window.__surfaces.frames.push({surface: d.surface, seq: d.seq, t: performance.now(), recv, emit: d.emit, w: d.width, h: d.height,
      center: px(d.width >> 1, d.height >> 1), corner: px(2, 2), sum});
    d.bitmap.close();
    // A click and a key on the pane, as the dashboard forwards them.
    if (d.seq === 5) {
      w.postMessage({t: "input", surface: d.surface, kind: "pointer-down", x: 10, y: 20});
      w.postMessage({t: "input", surface: d.surface, kind: "key-down", code: "KeyA", text: "A", shift: true});
      // The pointer locked to the pane (the guest asked: a "capture" event),
      // a right button press and a relative motion.
      w.postMessage({t: "input", surface: d.surface, kind: "button-down", button: 2, x: 30, y: 40});
      w.postMessage({t: "input", surface: d.surface, kind: "pointer-motion", dx: -7, dy: 3});
    }
  }
};
// A worker error is recorded on its own: it must not replace a report that
// already arrived (as when a late message hit a Go program that had
// exited), and it fails the test either way.
w.onerror = (e) => {
  window.__workerErrors = (window.__workerErrors || []).concat(e.message);
  if (window.__report === undefined) window.__report = JSON.stringify({error: "worker: " + e.message});
};
window.__worker = w;
</script>`

type surfaceLog struct {
	Events []struct {
		Op            string `json:"op"`
		Capture       bool   `json:"capture"`
		Surface       int    `json:"surface"`
		Container     string `json:"container"`
		Width, Height int
	} `json:"events"`
	Frames []struct {
		Surface int     `json:"surface"`
		Seq     int     `json:"seq"`
		T       float64 `json:"t"`
		Recv    float64 `json:"recv"`
		Emit    float64 `json:"emit"`
		W, H    int
		Center  []int  `json:"center"`
		Corner  []int  `json:"corner"`
		Sum     uint32 `json:"sum"`
	} `json:"frames"`
}

const engineWorker = `importScripts("wasm_exec.js");
const go = new Go();
// Milestones to the page's console, and a failure posted as {fail}: the page
// takes it as the report only if the engine's own report has not arrived.
const t0 = performance.now(), ms = () => Math.round(performance.now() - t0) + " ms";
const say = (s) => postMessage({log: s});
say("fetching enginetest.wasm");
WebAssembly.instantiateStreaming(fetch("enginetest.wasm"), go.importObject)
  .then((r) => { say("instantiated after " + ms() + ", running"); return go.run(r.instance); })
  .catch((e) => { say("failed after " + ms() + ": " + e + "\n" + (e && e.stack)); postMessage({fail: "engine worker: " + e}); });`

func build(t *testing.T, root, out, pkg, goos string) {
	t.Helper()
	cmd := exec.Command("go", "build", "-o", out, pkg)
	cmd.Dir = root
	cmd.Env = append(os.Environ(), "GOOS="+goos, "GOARCH=wasm", "CGO_ENABLED=0")
	if b, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("build %s: %v\n%s", pkg, err, b)
	}
}

// TestContainersOnWebGPU runs real containers in the engine's browser
// executor with this module's host modules: examples/compute (wasi:webgpu:
// vector add and matmul checked against the CPU inside the guest) and
// examples/mnist (wasi-nn on the CPU and on the GPU), with and without the
// gpu capability.
func TestContainersOnWebGPU(t *testing.T) {
	if browserName() != "chromium" {
		t.Skip("surfaces and late-message checks drive the page through Playwright (Chromium); the Firefox and Safari lanes cover the batch module and the ONNX tests")
	}
	root, err := filepath.Abs("..")
	if err != nil {
		t.Fatal(err)
	}
	site := t.TempDir()
	build(t, root, filepath.Join(site, "enginetest.wasm"), "./internal/cmd/enginetest", "js")
	build(t, root, filepath.Join(site, "compute.wasm"), "./examples/compute", "wasip1")
	build(t, root, filepath.Join(site, "mnist.wasm"), "./examples/mnist", "wasip1")
	build(t, root, filepath.Join(site, "triangle.wasm"), "./examples/triangle", "wasip1")
	wasmExec, err := os.ReadFile(filepath.Join(runtime.GOROOT(), "lib", "wasm", "wasm_exec.js"))
	if err != nil {
		t.Fatal(err)
	}
	cases := []engineCase{
		{Name: "compute", Module: "compute.wasm", GPU: true},
		{Name: "compute-no-gpu", Module: "compute.wasm"},
		{Name: "compute-quota", Module: "compute.wasm", Args: []string{"quota"}, GPU: true},
		{Name: "mnist-cpu", Module: "mnist.wasm"},
		{Name: "mnist-gpu", Module: "mnist.wasm", Args: []string{"gpu"}, GPU: true},
		{Name: "mnist-gpu-no-cap", Module: "mnist.wasm", Args: []string{"gpu"}},
		{Name: "triangle", Module: "triangle.wasm", Args: []string{"60"}, GPU: true},
		// The page clicks and types on every surface at its 5th frame.
		{Name: "triangle-input", Module: "triangle.wasm", Args: []string{"40", "input"}, GPU: true},
	}
	cs, _ := json.Marshal(cases)
	files := map[string][]byte{"index.html": []byte(enginePage), "engine.js": []byte(engineWorker), "wasm_exec.js": wasmExec,
		"container-worker.js": browser.WorkerJS, "cases.json": cs}
	for name, body := range files {
		if err := os.WriteFile(filepath.Join(site, name), body, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	fs := http.FileServer(http.Dir(site))
	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Shared memory (the SAB bridge) needs cross-origin isolation.
		w.Header().Set("Cross-Origin-Opener-Policy", "same-origin")
		w.Header().Set("Cross-Origin-Embedder-Policy", "require-corp")
		fs.ServeHTTP(w, r)
	})
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	srv := &http.Server{Handler: handler}
	go srv.Serve(ln)
	defer srv.Close()

	pw, err := playwright.Run()
	if err != nil {
		t.Fatal(err)
	}
	defer pw.Stop()
	channel := os.Getenv("GPU_E2E_CHANNEL")
	if channel == "" {
		channel = "chromium"
	}
	opts := playwright.BrowserTypeLaunchOptions{Headless: playwright.Bool(true), Channel: playwright.String(channel)}
	allowFallback := os.Getenv("GPU_E2E_ALLOW_FALLBACK") == "1"
	q := ""
	if allowFallback {
		opts.Args = []string{"--enable-unsafe-webgpu"}
		q = "?fallback=1"
	}
	// GPU_E2E_ARGS adds browser flags, e.g. --use-webgpu-adapter=swiftshader
	// to reproduce the Linux lane on another machine.
	opts.Args = append(opts.Args, strings.Fields(os.Getenv("GPU_E2E_ARGS"))...)
	b, err := pw.Chromium.Launch(opts)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	p, err := b.NewPage()
	if err != nil {
		t.Fatal(err)
	}
	console := watchConsole(t, p)
	if _, err := p.Goto(fmt.Sprintf("http://localhost:%d/index.html%s", ln.Addr().(*net.TCPAddr).Port, q)); err != nil {
		t.Fatal(err)
	}
	if _, err := p.WaitForFunction("() => window.__report !== undefined", nil, playwright.PageWaitForFunctionOptions{Timeout: playwright.Float(600000)}); err != nil {
		t.Fatalf("%v\nconsole: %s", err, console)
	}
	v, _ := p.Evaluate("window.__report")
	var rep engineReport
	if err := json.Unmarshal([]byte(v.(string)), &rep); err != nil {
		t.Fatal(err)
	}
	if rep.Error != "" {
		t.Fatalf("engine worker: %s\nconsole: %s", rep.Error, console)
	}
	// The page keeps talking to the worker after the report (a frame
	// acknowledgement or an input event can still be in flight, as from a
	// dashboard): the worker must still answer, not throw "Go program has
	// already exited". A late message is sent on purpose.
	late, err := p.Evaluate(`new Promise((done) => {
	  window.__worker.postMessage({t: "frame-ack", surface: 1, seq: 1e6});
	  window.__worker.postMessage({t: "input", surface: 1, kind: "pointer-move", x: 1, y: 1});
	  setTimeout(() => done(JSON.stringify(window.__workerErrors || [])), 500);
	})`)
	if err != nil {
		t.Fatal(err)
	}
	if late != "[]" {
		t.Errorf("worker errors after its report: %v", late)
	}
	a := rep.Adapter
	what := "GPU"
	if a.Fallback || strings.Contains(strings.ToLower(a.Architecture+a.Vendor), "swiftshader") {
		what = "FALLBACK (software, not a GPU)"
		if !allowFallback {
			t.Fatalf("adapter %s %s is a fallback adapter: this run cannot prove the GPU path", a.Vendor, a.Architecture)
		}
	}
	t.Logf("adapter %s %s: %s", a.Vendor, a.Architecture, what)
	want := map[string]struct {
		exit int
		out  []string
	}{
		"compute":          {0, []string{"vector add: 1048576 elements match the CPU", "matmul 256x256: 65536 elements match the CPU"}},
		"compute-no-gpu":   {2, []string{"no GPU adapter"}},
		"compute-quota":    {134, []string{"buffer 3\n"}}, // the 5th 64 MiB buffer traps (ExitTrap)
		"mnist-cpu":        {0, []string{"digit 7 (p=1.000)"}},
		"mnist-gpu":        {0, []string{"digit 7 (p=1.000)"}},
		"mnist-gpu-no-cap": {1, nil},
		"triangle":         {0, []string{"60 frames in"}},
		"triangle-input":   {0, []string{"pointer-down 10,20\n", "key-down key-a \"A\" shift=true\n", "button-down 2 30,40\n", "pointer-motion -7,3\n", "40 frames in"}},
	}
	for _, r := range rep.Results {
		w := want[r.Name]
		ok := r.Exit == w.exit
		for _, s := range w.out {
			ok = ok && strings.Contains(r.Stdout, s)
		}
		switch r.Name {
		case "mnist-gpu-no-cap":
			ok = ok && strings.Contains(r.Stderr, "unsupported operation")
		case "compute-quota":
			ok = ok && strings.Contains(r.Error, "GPU memory quota") && !strings.Contains(r.Stdout, "buffer 4")
		}
		t.Logf("%s (%.0f ms): exit %d\n%s%s", r.Name, r.Ms, r.Exit, r.Stdout, r.Stderr)
		if !ok {
			t.Errorf("%s: exit %d (%s), stdout %q, stderr %q; want exit %d with %q", r.Name, r.Exit, r.Error, r.Stdout, r.Stderr, w.exit, w.out)
		}
	}
	if len(rep.Results) != len(cases) {
		t.Errorf("%d results for %d cases", len(rep.Results), len(cases))
	}
	// The triangles configure a surface and drop it at exit without
	// unconfiguring: dropping must release the WebGPU context.
	if rep.ConfiguredSurfaces != 0 {
		t.Errorf("%d surfaces still hold a WebGPU context after every container ended", rep.ConfiguredSurfaces)
	}
	checkSurfaces(t, p)
}

// checkPacing checks the spacing of the frames the pacer emitted, on the
// worker's clock at the emit (the page's receive time carries its own
// queueing: on #70's ubuntu lane the page's first frames were handled late and
// then in a burst, 15.92 ms over 59 intervals where the worker emitted every
// 16.6; gpu#71). The first 10 frames are start-up (pipeline, first draw: one
// interval of 68 to 72 ms) and are left out. Of the rest:
//   - the MEAN at least 1000/60 - 1.0 ms everywhere (the median of the macOS
//     runner's bursts was 16.0 on one run, so the median cannot hold a lower
//     bound there; over 50 intervals a schedule of absolute deadlines cannot
//     beat the interval by more than one interval / 50 = 0.33 ms; a lower bound: a pacer that lets
//     frames out faster than 60 per second);
//   - the MEDIAN at most 1000/60 + 0.4 ms where GPU_E2E_PACING_TIGHT=1 (the ubuntu lane
//     and a quiet machine). The ubuntu lane's per-frame spread is 15.8 to 17.5 ms
//     with a median of 16.65; with the pre-#70 scheduling (next = now + interval)
//     it is 16.8 to 22.3 with a median of 17.43 (the headless Linux timer wakes
//     0.8 ms late; Chromium on macOS, 2.7 ms). The macOS CI runner emits a
//     frame every 9 to 52 ms whatever the pacer does (median about 19, a shared
//     virtual machine), so it cannot hold an upper bound.
//
// pacer_test.go asserts the schedule on a fake clock everywhere.
func checkPacing(t *testing.T, frames []struct {
	Surface int     `json:"surface"`
	Seq     int     `json:"seq"`
	T       float64 `json:"t"`
	Recv    float64 `json:"recv"`
	Emit    float64 `json:"emit"`
	W, H    int
	Center  []int  `json:"center"`
	Corner  []int  `json:"corner"`
	Sum     uint32 `json:"sum"`
}) {
	t.Helper()
	var iv []float64
	for i := 11; i < len(frames); i++ {
		iv = append(iv, frames[i].Emit-frames[i-1].Emit)
	}
	if len(iv) < 20 {
		t.Fatalf("%d intervals to check, want at least 20", len(iv))
	}
	sorted := slices.Clone(iv)
	slices.Sort(sorted)
	med, mean := sorted[len(sorted)/2], 0.0
	for _, v := range iv {
		mean += v / float64(len(iv))
	}
	t.Logf("frame intervals at the emit, after the first 10: median %.2f ms, mean %.2f, min %.1f, max %.1f (interval %.2f)", med, mean, sorted[0], sorted[len(sorted)-1], 1000.0/60)
	const interval, lowTol, highTol = 1000.0 / 60, 1.0, 0.4
	if mean < interval-lowTol {
		t.Errorf("mean frame interval %.2f ms, want at least %.2f: the pacer lets frames out faster than 60 per second", mean, interval-lowTol)
	}
	if os.Getenv("GPU_E2E_PACING_TIGHT") == "1" && med > interval+highTol {
		t.Errorf("median frame interval %.2f ms, want at most %.2f: the pacer stretches the frame (gpu#69)", med, interval+highTol)
	}
}

// checkSurfaces checks what the page (playing the dashboard) received:
// two surfaces (triangle, then triangle-input), each opened and closed and
// named after its container; for the first, 60 frames in order, the
// triangle over the clear colour, frames that differ (it spins), and a
// rate within the 60 per second pacing.
func checkSurfaces(t *testing.T, p playwright.Page) {
	v, err := p.Evaluate("JSON.stringify(window.__surfaces)")
	if err != nil {
		t.Fatal(err)
	}
	var all surfaceLog
	if err := json.Unmarshal([]byte(v.(string)), &all); err != nil {
		t.Fatal(err)
	}
	var ops []string
	for _, e := range all.Events {
		ops = append(ops, e.Op)
	}
	if strings.Join(ops, ",") != "open,close,open,capture,close" || all.Events[0].Width != 320 || all.Events[0].Height != 240 {
		t.Fatalf("surface events %+v", all.Events)
	}
	// The second guest asked for the pointer lock ("capture") once.
	if c := all.Events[3]; !c.Capture || c.Surface != all.Events[2].Surface {
		t.Errorf("capture event %+v: want the second surface, wanted", c)
	}
	// The open event names the container (the engine's wasi.Config.Label,
	// set from runtime.Spec.ID).
	if a, b := all.Events[0].Container, all.Events[2].Container; a != "c-triangle" || b != "c-triangle-input" {
		t.Errorf("open events name containers %q, %q", a, b)
	}
	// The rest is about the first surface.
	s := all
	s.Frames = nil
	for _, f := range all.Frames {
		if f.Surface == all.Events[0].Surface {
			s.Frames = append(s.Frames, f)
		}
	}
	if len(s.Frames) != 60 {
		t.Fatalf("%d frames, want 60", len(s.Frames))
	}
	sums := map[uint32]bool{}
	for i, f := range s.Frames {
		if f.Seq != i+1 {
			t.Fatalf("frame %d has seq %d", i, f.Seq)
		}
		sums[f.Sum] = true
	}
	first, last := s.Frames[0], s.Frames[59]
	fps := 59 / ((last.T - first.T) / 1000)
	t.Logf("triangle: 60 frames, %.1f per second at the page; corner %v, centre %v", fps, first.Corner, first.Center)
	if fps > 66 {
		t.Errorf("%.1f frames per second: pacing to 60 not enforced", fps)
	}
	// The pacer schedules against absolute deadlines: the mean interval is the
	// FrameInterval (1/60 s), within 0.5 ms, not 2.7 ms above it (the late
	// wake-ups of the browser's timer, which used to add up).
	// The bound is asserted with GPU_E2E_PACING_STRICT=1 (a quiet machine; a CI
	// runner's page timestamps carry 15.9 to 19.6 ms); pacer_test.go asserts it on
	// a fake clock everywhere.
	checkPacing(t, s.Frames)
	// Every lane checks pixels. (Fully transparent frames mean the browser
	// could not back a WebGPU canvas: on headless Linux it needs Skia on
	// Vulkan, docs/DESIGN.md "Surfaces".)
	// Clear colour (0.05, 0.05, 0.1) in the corner, the triangle (its
	// colours are bright) in the middle.
	if c := first.Corner; c[0] > 30 || c[1] > 30 || c[2] > 45 || c[2] < 10 {
		t.Errorf("corner pixel %v is not the clear colour", c)
	}
	if c := first.Center; c[0]+c[1]+c[2] < 200 {
		t.Errorf("centre pixel %v: no triangle drawn", c)
	}
	if len(sums) < 30 {
		t.Errorf("only %d distinct frames of 60: the triangle does not spin", len(sums))
	}
}
