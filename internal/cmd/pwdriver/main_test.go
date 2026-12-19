package main

import (
	"bytes"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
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
// are grouped layouts, the first with a second constant beside it (as in
// v0.6100.0, 1.61.1) and the second a group of one (1.49.1); the old
// arithmetic rule got the version wrong. The one-line layout of v0.4902.0 is
// in the next test.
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

// The one-line constant of v0.4902.0 is read, and comments are not
// declarations: a commented-out older value or a mention in prose is ignored.
func TestDriverVersionOneLineAndComments(t *testing.T) {
	for name, tc := range map[string]struct{ src, want string }{
		"one line":                  {"package playwright\n\nconst playwrightCliVersion = \"1.49.1\"\n", "1.49.1"},
		"line comment":              {"package playwright\n\n// const playwrightCliVersion = \"1.40.0\"\nconst playwrightCliVersion = \"1.49.1\" // was \"1.40.0\"\n", "1.49.1"},
		"block comment":             {"package playwright\n\n/*\nconst playwrightCliVersion = \"1.40.0\"\n*/\nconst playwrightCliVersion = \"1.49.1\"\n", "1.49.1"},
		"two names":                 {"package playwright\n\nconst a, playwrightCliVersion = \"9.9.9\", \"1.49.1\"\n", "1.49.1"},
		"a var is not the constant": {"package playwright\n\nvar playwrightCliVersion = \"9.9.9\"\n\nconst playwrightCliVersion2 = \"8.8.8\"\n\nconst playwrightCliVersion = \"1.49.1\"\n", "1.49.1"},
	} {
		got, err := driverVersion(module(t, tc.src))
		if err != nil || got != tc.want {
			t.Errorf("%s: driverVersion = %q, %v; want %q", name, got, err, tc.want)
		}
	}
}

// Only a comment, a value that is not a plain string literal, or a file that
// is not Go gives no version.
func TestDriverVersionRefusesWhatIsNotADeclaration(t *testing.T) {
	// Each refusal is asserted by its own words, so one guard cannot stand in
	// for another.
	const exactlyOne, notString, notXYZ = "want exactly one", "not a string literal", "is not X.Y.Z"
	for name, tc := range map[string]struct{ src, why string }{
		"only a comment":       {"package playwright\n\n// const playwrightCliVersion = \"1.49.1\"\n", exactlyOne},
		"a different constant": {"package playwright\n\nconst playwrightCliVersionX = \"1.49.1\"\n", exactlyOne},
		"two lines apart":      {"package playwright\n\nconst playwrightCliVersion = \"1.49.1\"\nconst (\n\tplaywrightCliVersion = \"1.49.1\"\n)\n", exactlyOne},
		"computed":             {"package playwright\n\nconst playwrightCliVersion = \"1.49\" + \".1\"\n", notString},
		"a number":             {"package playwright\n\nconst playwrightCliVersion = 1\n", notString},
		"no value of its own":  {"package playwright\n\nconst (\n\ta = \"1.2.3\"\n\tplaywrightCliVersion\n)\n", notString},
		"a character":          {"package playwright\n\nconst playwrightCliVersion = '1'\n", notString},
		"not X.Y.Z":            {"package playwright\n\nconst playwrightCliVersion = \"1.49\"\n", notXYZ},
		// The two anchors of versionRe: without ^ the prefix is accepted,
		// without $ the suffix is.
		"a prefix":   {"package playwright\n\nconst playwrightCliVersion = \"v1.49.1\"\n", notXYZ},
		"a suffix":   {"package playwright\n\nconst playwrightCliVersion = \"1.49.1-beta\"\n", notXYZ},
		"a newline":  {"package playwright\n\nconst playwrightCliVersion = \"1.49.1\\n\"\n", notXYZ},
		"empty":      {"package playwright\nconst playwrightCliVersion = \"\"\n", notXYZ},
		"malformed":  {"package playwright\nconst (\n\tplaywrightCliVersion = \"1.6x.1\"\n)\n", notXYZ},
		"absent":     {"package playwright\n", exactlyOne},
		"two groups": {"package playwright\nconst (\n\tplaywrightCliVersion = \"1.61.1\"\n\tplaywrightCliVersion = \"1.61.2\"\n)\n", exactlyOne},
		"not go":     {"playwrightCliVersion = \"1.49.1\"\n", "expected 'package'"},
	} {
		got, err := driverVersion(module(t, tc.src))
		if err == nil {
			t.Errorf("%s: driverVersion = %q, want an error", name, got)
			continue
		}
		if !strings.Contains(err.Error(), tc.why) {
			t.Errorf("%s: error %q, want it to say %q", name, err, tc.why)
		}
	}
}

// A missing, moved, duplicated or malformed constant is refused, none yields
// a driver version.
func TestDriverVersionRefusesTwoConstants(t *testing.T) {
	src := "package playwright\nconst (\n\tplaywrightCliVersion = \"1.61.1\"\n\tplaywrightCliVersion = \"1.61.2\"\n)\n"
	got, err := driverVersion(module(t, src))
	if err == nil || !strings.Contains(err.Error(), "found 2") {
		t.Errorf("driverVersion = %q, %v, want the refusal that says found 2", got, err)
	}
}

// The error of an unreadable run.go is the one reported, not a count.
func TestDriverVersionReportsAnUnreadableFile(t *testing.T) {
	_, err := driverVersion(t.TempDir())
	if !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("err = %v, want it to wrap fs.ErrNotExist", err)
	}
}

// An empty directory (a module that is not downloaded) never falls back to
// the working directory: run.go there would otherwise be read.
func TestDriverVersionRefusesAnEmptyDirectory(t *testing.T) {
	t.Chdir(module(t, "package playwright\nconst (\n\tplaywrightCliVersion = \"1.64.1\"\n)\n"))
	got, err := driverVersion("")
	if err == nil || !strings.Contains(err.Error(), "empty module directory") {
		t.Errorf("driverVersion(\"\") = %q, %v, want the empty-directory refusal", got, err)
	}
}

func TestDriverVersionRefuses(t *testing.T) {
	for name, tc := range map[string]struct{ src, why string }{
		"malformed": {"package playwright\nconst (\n\tplaywrightCliVersion = \"1.6x.1\"\n)\n", "is not X.Y.Z"},
		"empty":     {"package playwright\nconst (\n\tplaywrightCliVersion = \"\"\n)\n", "is not X.Y.Z"},
		"absent":    {"package playwright\n", "want exactly one"},
	} {
		got, err := driverVersion(module(t, tc.src))
		if err == nil || !strings.Contains(err.Error(), tc.why) {
			t.Errorf("%s: driverVersion = %q, %v, want an error saying %q", name, got, err, tc.why)
		}
	}
}

// The argument count is checked first, before anything is read.
func TestRunArgumentCount(t *testing.T) {
	var out, errw bytes.Buffer
	d := module(t, "package playwright\nconst (\n\tplaywrightCliVersion = \"1.64.1\"\n)\n")
	if c := run([]string{d, d}, &out, &errw); c != 2 || out.Len() != 0 {
		t.Fatalf("two args: run = %d, %q, want 2", c, out.String())
	}
	if !strings.Contains(errw.String(), "usage: pwdriver") {
		t.Fatalf("two args: stderr %q, want the usage text", errw.String())
	}
	errw.Reset()
	if c := run(nil, &out, &errw); c != 2 || !strings.Contains(errw.String(), "usage: pwdriver") {
		t.Fatalf("no args: run = %d, %q, want 2 and the usage text", c, errw.String())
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
}
