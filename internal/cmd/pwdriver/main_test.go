package main

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"
)

func module(t *testing.T, runGo string) string {
	t.Helper()
	d := t.TempDir()
	if err := os.WriteFile(filepath.Join(d, "run.go"), []byte(runGo), 0o644); err != nil {
		t.Fatal(err)
	}
	return d
}

// The version comes from the constant, not from the module version: these
// are the layouts of v0.6100.0 (1.61.1) and v0.4902.0 (1.49.1), which the
// old arithmetic rule got wrong.
func TestDriverVersionReadsTheConstant(t *testing.T) {
	for want, src := range map[string]string{
		"1.61.1": "package playwright\n\nconst (\n\tplaywrightCliVersion = \"1.61.1\"\n\tother = \"9.9.9\"\n)\n",
		"1.49.1": "package playwright\n\nconst (\n\tplaywrightCliVersion = \"1.49.1\"\n)\n",
	} {
		got, err := driverVersion(module(t, src))
		if err != nil || got != want {
			t.Errorf("driverVersion = %q, %v; want %q", got, err, want)
		}
	}
}

// A missing, moved, duplicated or malformed constant is refused, none yields
// a driver version.
func TestDriverVersionRefuses(t *testing.T) {
	for name, src := range map[string]string{
		"absent":    "package playwright\n",
		"malformed": "package playwright\nconst playwrightCliVersion = \"1.6x.1\"\n",
		"two":       "package playwright\nconst (\n\tplaywrightCliVersion = \"1.61.1\"\n\tplaywrightCliVersion = \"1.61.2\"\n)\n",
		"empty":     "package playwright\nconst playwrightCliVersion = \"\"\n",
	} {
		if got, err := driverVersion(module(t, src)); err == nil {
			t.Errorf("%s: driverVersion = %q, want an error", name, got)
		}
	}
	if got, err := driverVersion(t.TempDir()); err == nil {
		t.Errorf("no run.go: driverVersion = %q, want an error", got)
	}
}

func TestRun(t *testing.T) {
	d := module(t, "package playwright\nconst (\n\tplaywrightCliVersion = \"1.64.1\"\n)\n")
	var out, errw bytes.Buffer
	if c := run([]string{d}, &out, &errw); c != 0 || out.String() != "1.64.1\n" || errw.Len() != 0 {
		t.Fatalf("run = %d, %q, %q", c, out.String(), errw.String())
	}
	out.Reset()
	if c := run([]string{t.TempDir()}, &out, &errw); c != 1 || out.Len() != 0 || errw.Len() == 0 {
		t.Fatalf("unreadable: run = %d, %q, %q", c, out.String(), errw.String())
	}
	out.Reset()
	if c := run(nil, &out, &errw); c != 2 {
		t.Fatalf("no args: run = %d, want 2", c)
	}
	if c := run([]string{d, d}, &out, &errw); c != 2 || out.Len() != 0 {
		t.Fatalf("two args: run = %d, %q, want 2", c, out.String())
	}
}
