// Command pwdriver prints the Playwright driver version that a playwright-go
// module embeds. It reads it from the module's own source: the constant
// playwrightCliVersion in run.go of the directory given as its argument (CI
// passes `go list -m -f '{{.Dir}}' github.com/mxschmitt/playwright-go`).
//
// The version number of the module does NOT determine it: v0.6100.0 embeds
// 1.61.1 and v0.4902.0 embeds 1.49.1, not the 1.61.0 and 1.49.2 that a rule
// "v0.MMNN.P -> 1.MM.N" would give. So the constant is the only source, and
// anything that does not look like it is refused with exit status 1 (a
// moved constant or a changed layout fails the step loudly instead of
// yielding an empty or wrong driver version, gpu#19, gpu#102).
package main

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
)

var osExit = os.Exit

const cliVersionName = "playwrightCliVersion"

var versionRe = regexp.MustCompile(`^[0-9]+\.[0-9]+\.[0-9]+$`)

// driverVersion returns the driver version embedded by the module at dir.
func driverVersion(dir string) (string, error) {
	if dir == "" {
		// `go list -m -f '{{.Dir}}'` prints an empty line for a module that
		// is not downloaded: refuse it rather than read ./run.go.
		return "", fmt.Errorf("pwdriver: empty module directory (module not downloaded?)")
	}
	path := filepath.Join(dir, "run.go")
	src, err := os.ReadFile(path)
	if err != nil {
		return "", fmt.Errorf("pwdriver: %w", err)
	}
	// The file is parsed, not searched: a comment that mentions the constant
	// is not a declaration, and the one-line form `const playwrightCliVersion
	// = "X.Y.Z"` is as good as the grouped one.
	f, err := parser.ParseFile(token.NewFileSet(), path, src, parser.SkipObjectResolution)
	if err != nil {
		return "", fmt.Errorf("pwdriver: %w", err)
	}
	var found []ast.Expr
	for _, d := range f.Decls {
		gd, ok := d.(*ast.GenDecl)
		if !ok || gd.Tok != token.CONST {
			continue
		}
		for _, s := range gd.Specs {
			vs := s.(*ast.ValueSpec)
			for i, n := range vs.Names {
				if n.Name != cliVersionName {
					continue
				}
				var v ast.Expr // nil: declared without a value of its own
				if i < len(vs.Values) {
					v = vs.Values[i]
				}
				found = append(found, v)
			}
		}
	}
	var only ast.Expr // nil when nothing was found; no index to run off
	for _, e := range found {
		only = e
	}
	if len(found) != 1 {
		return "", fmt.Errorf("pwdriver: %s: want exactly one %s = \"X.Y.Z\", found %d", path, cliVersionName, len(found))
	}
	v, ok := stringLiteral(only)
	if !ok {
		return "", fmt.Errorf("pwdriver: %s: %s is not a string literal", path, cliVersionName)
	}
	if !versionRe.MatchString(v) {
		return "", fmt.Errorf("pwdriver: %s: %s = %q is not X.Y.Z", path, cliVersionName, v)
	}
	return v, nil
}

// stringLiteral returns the value of e when it is a plain string literal.
func stringLiteral(e ast.Expr) (string, bool) {
	if lit, ok := e.(*ast.BasicLit); ok && lit.Kind == token.STRING {
		v, err := strconv.Unquote(lit.Value)
		return v, err == nil
	}
	return "", false
}

func run(args []string, out, errw io.Writer) int {
	if len(args) != 1 {
		fmt.Fprintln(errw, "usage: pwdriver <playwright-go module directory>")
		return 2
	}
	d, err := driverVersion(args[0])
	if err != nil {
		fmt.Fprintln(errw, err)
		return 1
	}
	fmt.Fprintln(out, d)
	return 0
}

func main() { osExit(run(os.Args[1:], os.Stdout, os.Stderr)) }
