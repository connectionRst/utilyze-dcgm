//go:build linux

package dcgm

import (
	"errors"
	"os"
	"path/filepath"
	"sync"
)

// ErrNotLocated is returned when libdcgm cannot be found on the host.
var ErrNotLocated = errors.New("libdcgm not found; install 'datacenter-gpu-manager' or set LD_LIBRARY_PATH / UTLZ_DCGM_LIB")

var (
	// DCGM 3.x ships libdcgm.so.3, DCGM 4.x ships libdcgm.so.4. Newest first.
	libNames   = []string{"libdcgm.so.4", "libdcgm.so.3", "libdcgm.so"}
	searchDirs = []string{
		"/usr/lib/x86_64-linux-gnu",
		"/usr/lib64",
		"/usr/lib",
		"/usr/local/lib",
		"/usr/local/dcgm/lib",
	}

	once    sync.Once
	libPath string
)

// EnsureLocated finds the absolute path of libdcgm (the DCGM host library) so
// that the native sampler can dlopen it by full path.
//
// The native library parses LD_LIBRARY_PATH itself (via getenv) as a
// fallback, but doing it here is more robust and lets us fail early with a
// clear message. The result is exported to the native side through the
// UTLZ_DCGM_LIB environment variable before the sampler is created.
func EnsureLocated() error {
	once.Do(func() {
		// 1. Explicit override.
		if p := os.Getenv("UTLZ_DCGM_LIB"); p != "" {
			if _, err := os.Stat(p); err == nil {
				libPath = p
				return
			}
		}

		// 2. LD_LIBRARY_PATH entries.
		for _, dir := range filepath.SplitList(os.Getenv("LD_LIBRARY_PATH")) {
			if dir == "" {
				continue
			}
			if p := findInDir(dir); p != "" {
				libPath = p
				return
			}
		}

		// 3. Standard install locations.
		for _, dir := range searchDirs {
			if p := findInDir(dir); p != "" {
				libPath = p
				return
			}
		}
	})

	if libPath == "" {
		return ErrNotLocated
	}
	if err := os.Setenv("UTLZ_DCGM_LIB", libPath); err != nil {
		return err
	}
	return nil
}

func findInDir(dir string) string {
	for _, name := range libNames {
		p := filepath.Join(dir, name)
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	return ""
}

// LibPath returns the located absolute path ("" if not found).
func LibPath() string {
	return libPath
}
