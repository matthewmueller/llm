package standard

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/google/uuid"
	"github.com/matthewmueller/llm"
)

// New returns the simplified standard tool contract discussed for v1.
func New(root string, hc *http.Client) []llm.Tool {
	if hc == nil {
		hc = http.DefaultClient
	}
	r := &runtime{
		root:    root,
		http:    hc,
		procs:   map[string]*proc{},
		memory:  map[string]memoryItem{},
		started: time.Now(),
	}
	return []llm.Tool{
		r.execRunTool(),
		r.execStdinTool(),
		r.execPollTool(),
		r.execKillTool(),
		r.fsReadTool(),
		r.fsWriteTool(),
		r.fsListTool(),
		r.fsStatTool(),
		r.fsPatchTool(),
		r.httpFetchTool(),
		r.artifactPutTool(),
		r.artifactGetTool(),
		r.memorySaveTool(),
		r.memorySearchTool(),
	}
}

type runtime struct {
	root    string
	http    *http.Client
	started time.Time

	mu     sync.Mutex
	procs  map[string]*proc
	memory map[string]memoryItem
}

type proc struct {
	id      string
	cmd     *exec.Cmd
	stdin   ioWriteCloser
	stdout  *safeBuffer
	stderr  *safeBuffer
	doneCh  chan error
	started time.Time
	ended   time.Time
	exit    *int
}

type ioWriteCloser interface {
	Write([]byte) (int, error)
	Close() error
}

type safeBuffer struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (b *safeBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.b.Write(p)
}

func (b *safeBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.b.String()
}

func (b *safeBuffer) Last(max int) string {
	s := b.String()
	if max <= 0 || len(s) <= max {
		return s
	}
	return s[len(s)-max:]
}

func (r *runtime) resolve(path string) (string, error) {
	if path == "" {
		path = "."
	}
	root, err := filepath.Abs(r.root)
	if err != nil {
		return "", err
	}
	full := path
	if !filepath.IsAbs(path) {
		full = filepath.Join(root, path)
	}
	full, err = filepath.Abs(full)
	if err != nil {
		return "", err
	}
	rel, err := filepath.Rel(root, full)
	if err != nil {
		return "", err
	}
	if rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("path %q outside root", path)
	}
	return full, nil
}

// -------- exec.* --------

func (r *runtime) execRunTool() llm.Tool {
	type In struct {
		Command        string            `json:"command" is:"required" description:"Command string to execute"`
		Cwd            string            `json:"cwd" description:"Working directory"`
		Env            map[string]string `json:"env" description:"Environment variables"`
		TimeoutMS      int               `json:"timeout_ms" description:"Timeout in milliseconds"`
		Background     bool              `json:"background" description:"Run in background"`
		MaxOutputBytes int               `json:"max_output_bytes" description:"Maximum output bytes to return"`
	}
	type Out struct {
		OK        bool   `json:"ok"`
		ProcessID string `json:"process_id,omitempty"`
		ExitCode  *int   `json:"exit_code,omitempty"`
		Stdout    string `json:"stdout,omitempty"`
		Stderr    string `json:"stderr,omitempty"`
	}
	return llm.Func("exec.run", "Run a command in the sandbox (sync or background)", func(ctx context.Context, in In) (*Out, error) {
		if strings.TrimSpace(in.Command) == "" {
			return nil, errors.New("exec.run: command is required")
		}
		cwd, err := r.resolve(in.Cwd)
		if err != nil {
			return nil, err
		}
		if in.Background {
			cmd := exec.Command("sh", "-lc", in.Command)
			cmd.Dir = cwd
			cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
			for k, v := range in.Env {
				cmd.Env = append(cmd.Env, k+"="+v)
			}
			stdin, err := cmd.StdinPipe()
			if err != nil {
				return nil, err
			}
			stdout := &safeBuffer{}
			stderr := &safeBuffer{}
			cmd.Stdout = stdout
			cmd.Stderr = stderr
			if err := cmd.Start(); err != nil {
				return nil, err
			}
			p := &proc{id: uuid.NewString(), cmd: cmd, stdin: stdin, stdout: stdout, stderr: stderr, doneCh: make(chan error, 1), started: time.Now()}
			r.mu.Lock()
			r.procs[p.id] = p
			r.mu.Unlock()
			go func() {
				err := cmd.Wait()
				if ee := (&exec.ExitError{}); errors.As(err, &ee) {
					code := ee.ExitCode()
					p.exit = &code
				} else if err == nil {
					code := 0
					p.exit = &code
				}
				p.ended = time.Now()
				p.doneCh <- err
				close(p.doneCh)
			}()
			return &Out{OK: true, ProcessID: p.id}, nil
		}
		timeout := 10 * time.Second
		if in.TimeoutMS > 0 {
			timeout = time.Duration(in.TimeoutMS) * time.Millisecond
		}
		cctx, cancel := context.WithTimeout(ctx, timeout)
		defer cancel()
		cmd := exec.CommandContext(cctx, "sh", "-lc", in.Command)
		cmd.Dir = cwd
		for k, v := range in.Env {
			cmd.Env = append(cmd.Env, k+"="+v)
		}
		var outb, errb bytes.Buffer
		cmd.Stdout = &outb
		cmd.Stderr = &errb
		err = cmd.Run()
		exit := 0
		if err != nil {
			if ee := (&exec.ExitError{}); errors.As(err, &ee) {
				exit = ee.ExitCode()
			} else {
				return nil, err
			}
		}
		if in.MaxOutputBytes > 0 {
			if outb.Len() > in.MaxOutputBytes {
				b := outb.Bytes()
				outb.Reset()
				outb.Write(b[len(b)-in.MaxOutputBytes:])
			}
			if errb.Len() > in.MaxOutputBytes {
				b := errb.Bytes()
				errb.Reset()
				errb.Write(b[len(b)-in.MaxOutputBytes:])
			}
		}
		return &Out{OK: err == nil, ExitCode: &exit, Stdout: outb.String(), Stderr: errb.String()}, nil
	})
}

func (r *runtime) execStdinTool() llm.Tool {
	type In struct {
		ProcessID string `json:"process_id" is:"required"`
		Data      string `json:"data" is:"required"`
		EOF       bool   `json:"eof"`
		YieldMS   int    `json:"yield_ms"`
	}
	type Out struct {
		OK       bool  `json:"ok"`
		Stdout   string `json:"stdout,omitempty"`
		Stderr   string `json:"stderr,omitempty"`
		ExitCode *int   `json:"exit_code,omitempty"`
		Running  bool   `json:"running"`
	}
	return llm.Func("exec.stdin", "Write input to a running process", func(ctx context.Context, in In) (*Out, error) {
		p, err := r.getProc(in.ProcessID)
		if err != nil {
			return nil, err
		}
		if _, err := p.stdin.Write([]byte(in.Data)); err != nil {
			return nil, err
		}
		if in.EOF {
			_ = p.stdin.Close()
		}
		if in.YieldMS > 0 {
			select {
			case <-ctx.Done():
			case <-time.After(time.Duration(in.YieldMS) * time.Millisecond):
			}
		}
		running, exit := procState(p)
		return &Out{OK: true, Stdout: p.stdout.String(), Stderr: p.stderr.String(), ExitCode: exit, Running: running}, nil
	})
}

func (r *runtime) execPollTool() llm.Tool {
	type In struct {
		ProcessID      string `json:"process_id" is:"required"`
		YieldMS        int    `json:"yield_ms"`
		MaxOutputBytes int    `json:"max_output_bytes"`
	}
	type Out struct {
		OK       bool  `json:"ok"`
		Stdout   string `json:"stdout,omitempty"`
		Stderr   string `json:"stderr,omitempty"`
		ExitCode *int   `json:"exit_code,omitempty"`
		Running  bool   `json:"running"`
	}
	return llm.Func("exec.poll", "Poll output/status of a running process", func(ctx context.Context, in In) (*Out, error) {
		p, err := r.getProc(in.ProcessID)
		if err != nil {
			return nil, err
		}
		if in.YieldMS > 0 {
			select {
			case <-ctx.Done():
			case <-time.After(time.Duration(in.YieldMS) * time.Millisecond):
			}
		}
		running, exit := procState(p)
		stdout := p.stdout.String()
		stderr := p.stderr.String()
		if in.MaxOutputBytes > 0 {
			stdout = p.stdout.Last(in.MaxOutputBytes)
			stderr = p.stderr.Last(in.MaxOutputBytes)
		}
		return &Out{OK: true, Stdout: stdout, Stderr: stderr, ExitCode: exit, Running: running}, nil
	})
}

func (r *runtime) execKillTool() llm.Tool {
	type In struct {
		ProcessID string `json:"process_id" is:"required"`
		Signal    string `json:"signal"`
	}
	type Out struct {
		OK       bool `json:"ok"`
		Killed   bool `json:"killed"`
		ExitCode *int `json:"exit_code,omitempty"`
	}
	return llm.Func("exec.kill", "Stop a running process", func(ctx context.Context, in In) (*Out, error) {
		p, err := r.getProc(in.ProcessID)
		if err != nil {
			return nil, err
		}
		_ = in.Signal // currently SIGTERM only
		if p.cmd.Process != nil {
			_ = p.cmd.Process.Signal(syscall.SIGTERM)
		}
		running, exit := procState(p)
		return &Out{OK: true, Killed: !running, ExitCode: exit}, nil
	})
}

func (r *runtime) getProc(id string) (*proc, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	p, ok := r.procs[id]
	if !ok {
		return nil, fmt.Errorf("process %q not found", id)
	}
	return p, nil
}

func procState(p *proc) (bool, *int) {
	select {
	case <-p.doneCh:
		return false, p.exit
	default:
		return true, nil
	}
}

// -------- fs.* --------

func (r *runtime) fsReadTool() llm.Tool {
	type In struct {
		Path     string `json:"path" is:"required"`
		Offset   int    `json:"offset"`
		Limit    int    `json:"limit"`
		Encoding string `json:"encoding"`
	}
	type Out struct {
		OK         bool   `json:"ok"`
		Path       string `json:"path"`
		Content    string `json:"content"`
		Truncated  bool   `json:"truncated"`
		NextOffset *int   `json:"next_offset,omitempty"`
	}
	return llm.Func("fs.read", "Read a file from sandbox workspace", func(ctx context.Context, in In) (*Out, error) {
		full, err := r.resolve(in.Path)
		if err != nil {
			return nil, err
		}
		b, err := os.ReadFile(full)
		if err != nil {
			return nil, err
		}
		start := in.Offset
		if start < 0 || start > len(b) {
			start = 0
		}
		end := len(b)
		truncated := false
		var next *int
		if in.Limit > 0 && start+in.Limit < end {
			end = start + in.Limit
			truncated = true
			n := end
			next = &n
		}
		return &Out{OK: true, Path: in.Path, Content: string(b[start:end]), Truncated: truncated, NextOffset: next}, nil
	})
}

func (r *runtime) fsWriteTool() llm.Tool {
	type In struct {
		Path       string `json:"path" is:"required"`
		Content    string `json:"content" is:"required"`
		Append     bool   `json:"append"`
		CreateDirs bool   `json:"create_dirs"`
		Atomic     bool   `json:"atomic"`
	}
	type Out struct {
		OK          bool   `json:"ok"`
		Path        string `json:"path"`
		BytesWritten int   `json:"bytes_written"`
	}
	return llm.Func("fs.write", "Write or append file content", func(ctx context.Context, in In) (*Out, error) {
		full, err := r.resolve(in.Path)
		if err != nil {
			return nil, err
		}
		if in.CreateDirs {
			if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
				return nil, err
			}
		}
		if in.Append {
			f, err := os.OpenFile(full, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
			if err != nil {
				return nil, err
			}
			defer f.Close()
			n, err := f.WriteString(in.Content)
			if err != nil {
				return nil, err
			}
			return &Out{OK: true, Path: in.Path, BytesWritten: n}, nil
		}
		if err := os.WriteFile(full, []byte(in.Content), 0o644); err != nil {
			return nil, err
		}
		return &Out{OK: true, Path: in.Path, BytesWritten: len(in.Content)}, nil
	})
}

func (r *runtime) fsListTool() llm.Tool {
	type In struct {
		Path      string `json:"path" is:"required"`
		Recursive bool   `json:"recursive"`
		Glob      string `json:"glob"`
		Limit     int    `json:"limit"`
		Offset    int    `json:"offset"`
	}
	type Entry struct {
		Path  string `json:"path"`
		Type  string `json:"type"`
		Size  int64  `json:"size"`
		MTime string `json:"mtime"`
	}
	type Out struct {
		OK         bool    `json:"ok"`
		Entries    []Entry `json:"entries"`
		Truncated  bool    `json:"truncated"`
		NextOffset *int    `json:"next_offset,omitempty"`
	}
	return llm.Func("fs.list", "List files/directories", func(ctx context.Context, in In) (*Out, error) {
		full, err := r.resolve(in.Path)
		if err != nil {
			return nil, err
		}
		entries := []Entry{}
		walkFn := func(path string, d fs.DirEntry, err error) error {
			if err != nil {
				return nil
			}
			if path == full {
				return nil
			}
			if !in.Recursive && filepath.Dir(path) != full {
				if d.IsDir() {
					return filepath.SkipDir
				}
				return nil
			}
			rel, _ := filepath.Rel(full, path)
			if in.Glob != "" {
				ok, _ := filepath.Match(in.Glob, filepath.Base(path))
				if !ok {
					return nil
				}
			}
			info, _ := d.Info()
			t := "file"
			if d.IsDir() {
				t = "dir"
			}
			entries = append(entries, Entry{Path: rel, Type: t, Size: info.Size(), MTime: info.ModTime().UTC().Format(time.RFC3339)})
			return nil
		}
		if err := filepath.WalkDir(full, walkFn); err != nil {
			return nil, err
		}
		sort.Slice(entries, func(i, j int) bool { return entries[i].Path < entries[j].Path })
		start := in.Offset
		if start < 0 || start > len(entries) {
			start = 0
		}
		end := len(entries)
		truncated := false
		var next *int
		if in.Limit > 0 && start+in.Limit < end {
			end = start + in.Limit
			truncated = true
			n := end
			next = &n
		}
		return &Out{OK: true, Entries: entries[start:end], Truncated: truncated, NextOffset: next}, nil
	})
}

func (r *runtime) fsStatTool() llm.Tool {
	type In struct{ Path string `json:"path" is:"required"` }
	type Out struct {
		OK     bool   `json:"ok"`
		Path   string `json:"path"`
		Type   string `json:"type"`
		Size   int64  `json:"size"`
		MTime  string `json:"mtime"`
		Mode   string `json:"mode"`
		Exists bool   `json:"exists"`
	}
	return llm.Func("fs.stat", "Get metadata for a path", func(ctx context.Context, in In) (*Out, error) {
		full, err := r.resolve(in.Path)
		if err != nil {
			return nil, err
		}
		info, err := os.Stat(full)
		if errors.Is(err, os.ErrNotExist) {
			return &Out{OK: true, Path: in.Path, Exists: false}, nil
		}
		if err != nil {
			return nil, err
		}
		t := "file"
		if info.IsDir() {
			t = "dir"
		}
		return &Out{OK: true, Path: in.Path, Type: t, Size: info.Size(), MTime: info.ModTime().UTC().Format(time.RFC3339), Mode: info.Mode().String(), Exists: true}, nil
	})
}

func (r *runtime) fsPatchTool() llm.Tool {
	type In struct {
		Patch  string `json:"patch" is:"required"`
		Strip  int    `json:"strip"`
		DryRun bool   `json:"dry_run"`
	}
	type Out struct {
		OK           bool     `json:"ok"`
		Applied      bool     `json:"applied"`
		ChangedFiles []string `json:"changed_files"`
		Stdout       string   `json:"stdout"`
		Stderr       string   `json:"stderr"`
	}
	return llm.Func("fs.patch", "Apply a unified patch", func(ctx context.Context, in In) (*Out, error) {
		args := []string{"apply", "--verbose"}
		if in.DryRun {
			args = append(args, "--check")
		}
		if in.Strip > 0 {
			args = append(args, fmt.Sprintf("-p%d", in.Strip))
		}
		cmd := exec.CommandContext(ctx, "git", args...)
		cwd, _ := r.resolve(".")
		cmd.Dir = cwd
		cmd.Stdin = strings.NewReader(in.Patch)
		var outb, errb bytes.Buffer
		cmd.Stdout = &outb
		cmd.Stderr = &errb
		err := cmd.Run()
		if err != nil {
			return &Out{OK: false, Applied: false, Stdout: outb.String(), Stderr: errb.String()}, nil
		}
		return &Out{OK: true, Applied: true, Stdout: outb.String(), Stderr: errb.String()}, nil
	})
}

// -------- http/artifact --------

func (r *runtime) httpFetchTool() llm.Tool {
	type In struct {
		URL              string            `json:"url" is:"required"`
		Method           string            `json:"method"`
		Headers          map[string]string `json:"headers"`
		Body             string            `json:"body"`
		TimeoutMS        int               `json:"timeout_ms"`
		MaxResponseBytes int               `json:"max_response_bytes"`
	}
	type Out struct {
		OK        bool              `json:"ok"`
		Status    int               `json:"status"`
		Headers   map[string]string `json:"headers"`
		Body      string            `json:"body"`
		Truncated bool              `json:"truncated"`
	}
	return llm.Func("http.fetch", "Perform outbound HTTP request", func(ctx context.Context, in In) (*Out, error) {
		method := in.Method
		if method == "" {
			method = http.MethodGet
		}
		if in.TimeoutMS > 0 {
			var cancel context.CancelFunc
			ctx, cancel = context.WithTimeout(ctx, time.Duration(in.TimeoutMS)*time.Millisecond)
			defer cancel()
		}
		req, err := http.NewRequestWithContext(ctx, method, in.URL, strings.NewReader(in.Body))
		if err != nil {
			return nil, err
		}
		for k, v := range in.Headers {
			req.Header.Set(k, v)
		}
		res, err := r.http.Do(req)
		if err != nil {
			return nil, err
		}
		defer res.Body.Close()
		b, _ := ioReadAllLimit(res.Body, in.MaxResponseBytes)
		headers := map[string]string{}
		for k, v := range res.Header {
			headers[k] = strings.Join(v, ",")
		}
		return &Out{OK: true, Status: res.StatusCode, Headers: headers, Body: string(b), Truncated: in.MaxResponseBytes > 0 && len(b) >= in.MaxResponseBytes}, nil
	})
}

func (r *runtime) artifactPutTool() llm.Tool {
	type In struct {
		Key         string         `json:"key" is:"required"`
		Content     string         `json:"content" is:"required"`
		ContentType string         `json:"content_type"`
		Metadata    map[string]any `json:"metadata"`
	}
	type Out struct {
		OK          bool   `json:"ok"`
		ArtifactURI string `json:"artifact_uri"`
		ETag        string `json:"etag"`
		Size        int    `json:"size"`
	}
	return llm.Func("artifact.put", "Persist content to artifact store", func(ctx context.Context, in In) (*Out, error) {
		full, err := r.resolve(filepath.Join(".artifacts", in.Key))
		if err != nil {
			return nil, err
		}
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			return nil, err
		}
		if err := os.WriteFile(full, []byte(in.Content), 0o644); err != nil {
			return nil, err
		}
		etag := fmt.Sprintf("%x", time.Now().UnixNano())
		if len(in.Metadata) > 0 || in.ContentType != "" {
			mfull := full + ".meta.json"
			meta := map[string]any{"content_type": in.ContentType, "metadata": in.Metadata, "etag": etag}
			mb, _ := json.Marshal(meta)
			_ = os.WriteFile(mfull, mb, 0o644)
		}
		return &Out{OK: true, ArtifactURI: "artifact://" + in.Key, ETag: etag, Size: len(in.Content)}, nil
	})
}

func (r *runtime) artifactGetTool() llm.Tool {
	type In struct {
		Key      string `json:"key" is:"required"`
		MaxBytes int    `json:"max_bytes"`
	}
	type Out struct {
		OK          bool           `json:"ok"`
		ArtifactURI string         `json:"artifact_uri"`
		Content     string         `json:"content"`
		ContentType string         `json:"content_type"`
		Metadata    map[string]any `json:"metadata"`
		Truncated   bool           `json:"truncated"`
	}
	return llm.Func("artifact.get", "Retrieve content from artifact store", func(ctx context.Context, in In) (*Out, error) {
		full, err := r.resolve(filepath.Join(".artifacts", in.Key))
		if err != nil {
			return nil, err
		}
		b, err := os.ReadFile(full)
		if err != nil {
			return nil, err
		}
		truncated := false
		if in.MaxBytes > 0 && len(b) > in.MaxBytes {
			b = b[:in.MaxBytes]
			truncated = true
		}
		out := &Out{OK: true, ArtifactURI: "artifact://" + in.Key, Content: string(b), Metadata: map[string]any{}, Truncated: truncated}
		if mb, err := os.ReadFile(full + ".meta.json"); err == nil {
			meta := map[string]any{}
			_ = json.Unmarshal(mb, &meta)
			if ct, ok := meta["content_type"].(string); ok {
				out.ContentType = ct
			}
			if md, ok := meta["metadata"].(map[string]any); ok {
				out.Metadata = md
			}
		}
		return out, nil
	})
}

// -------- memory --------

type memoryItem struct {
	ID        string    `json:"memory_id"`
	Text      string    `json:"text"`
	CreatedAt time.Time `json:"created_at"`
	ExpiresAt time.Time `json:"expires_at,omitempty"`
}

func (r *runtime) memorySaveTool() llm.Tool {
	type In struct {
		Text       string `json:"text" is:"required"`
		TTLSeconds int    `json:"ttl_seconds"`
	}
	type Out struct {
		OK       bool   `json:"ok"`
		MemoryID string `json:"memory_id"`
	}
	return llm.Func("memory.save", "Store a memory", func(ctx context.Context, in In) (*Out, error) {
		if strings.TrimSpace(in.Text) == "" {
			return nil, errors.New("memory.save: text is required")
		}
		id := uuid.NewString()
		item := memoryItem{ID: id, Text: in.Text, CreatedAt: time.Now().UTC()}
		if in.TTLSeconds > 0 {
			item.ExpiresAt = item.CreatedAt.Add(time.Duration(in.TTLSeconds) * time.Second)
		}
		r.mu.Lock()
		r.memory[id] = item
		r.mu.Unlock()
		return &Out{OK: true, MemoryID: id}, nil
	})
}

func (r *runtime) memorySearchTool() llm.Tool {
	type In struct {
		Query string `json:"query" is:"required"`
		Limit int    `json:"limit"`
	}
	type Item struct {
		MemoryID string `json:"memory_id"`
		Text     string `json:"text"`
	}
	type Out struct {
		OK    bool   `json:"ok"`
		Items []Item `json:"items"`
	}
	return llm.Func("memory.search", "Search memories", func(ctx context.Context, in In) (*Out, error) {
		q := strings.ToLower(strings.TrimSpace(in.Query))
		if q == "" {
			return nil, errors.New("memory.search: query is required")
		}
		limit := in.Limit
		if limit <= 0 {
			limit = 20
		}
		now := time.Now().UTC()
		items := []Item{}
		r.mu.Lock()
		defer r.mu.Unlock()
		for id, m := range r.memory {
			if !m.ExpiresAt.IsZero() && now.After(m.ExpiresAt) {
				delete(r.memory, id)
				continue
			}
			if strings.Contains(strings.ToLower(m.Text), q) {
				items = append(items, Item{MemoryID: m.ID, Text: m.Text})
			}
		}
		sort.Slice(items, func(i, j int) bool { return items[i].MemoryID < items[j].MemoryID })
		if len(items) > limit {
			items = items[:limit]
		}
		return &Out{OK: true, Items: items}, nil
	})
}

func ioReadAllLimit(body io.Reader, max int) ([]byte, error) {
	if max > 0 {
		return io.ReadAll(io.LimitReader(body, int64(max)))
	}
	return io.ReadAll(body)
}
