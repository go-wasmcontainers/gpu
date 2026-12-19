package main

import (
	"bytes"
	"testing"
)

func TestDriverVersion(t *testing.T) {
	for in, want := range map[string]string{
		"v0.6201.1": "1.62.1",
		"v0.6401.0": "1.64.1",
		"v0.5700.3": "1.57.0",
		"v0.6410.2": "1.64.10",
	} {
		got, err := driverVersion(in)
		if err != nil || got != want {
			t.Errorf("driverVersion(%q) = %q, %v; want %q", in, got, err, want)
		}
	}
}

// The malformed forms of gpu#102 are refused, none yields a driver version.
func TestDriverVersionRefusesMalformed(t *testing.T) {
	for _, in := range []string{
		"", "v0.10001.0", "v0.64.0", "v0.6401", "6401.0", "v1.6401.0",
		"v0.6401.0-0.20260101000000-abcdef123456", "v0.6401.0+incompatible", "v0.64x1.0", "v0.6401.",
	} {
		if got, err := driverVersion(in); err == nil {
			t.Errorf("driverVersion(%q) = %q, want an error", in, got)
		}
	}
}

func TestRun(t *testing.T) {
	var out, errw bytes.Buffer
	if c := run([]string{"v0.6401.0"}, &out, &errw); c != 0 || out.String() != "1.64.1\n" || errw.Len() != 0 {
		t.Fatalf("run = %d, %q, %q", c, out.String(), errw.String())
	}
	out.Reset()
	if c := run([]string{"v0.10001.0"}, &out, &errw); c != 1 || out.Len() != 0 || errw.Len() == 0 {
		t.Fatalf("malformed: run = %d, %q, %q", c, out.String(), errw.String())
	}
	if c := run(nil, &out, &errw); c != 2 {
		t.Fatalf("no args: run = %d, want 2", c)
	}
}
