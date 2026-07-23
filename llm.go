package llm

import (
	"context"
	"fmt"
	"iter"
	"log/slog"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/matthewmueller/llm/internal/batch"
	"golang.org/x/sync/errgroup"
)

// Message represents a chat message
type Message struct {
	Role       string    `json:"role,omitzero"`
	Content    string    `json:"content,omitzero"`
	Thinking   string    `json:"thinking,omitzero"`     // For chain-of-thought / thinking content
	ToolCall   *ToolCall `json:"tool_call,omitzero"`    // For assistant messages that invoke a tool
	ToolCallID string    `json:"tool_call_id,omitzero"` // For tool results, the ID of the tool call being responded to
}

// Model represents an available model
type Model struct {
	Provider string     // Provider name
	ID       string     // Model identifier
	Meta     *ModelMeta // Model metadata (nil if not available)
}

// Manually curated information about the model
type ModelMeta struct {
	DisplayName     string    // Human-friendly name for the model (if available)
	KnowledgeCutoff time.Time // Zero time if unknown
	ContextWindow   int       // Maximum context window in tokens
	MaxOutputTokens int       // Maximum output tokens (if known)
	HasReasoning    bool      // Whether the model supports chain-of-thought / reasoning
}

type ChatRequest struct {
	Model    string
	Thinking Thinking
	Tools    []*ToolSchema
	Messages []*Message
	Schema   map[string]any
}

// Provider interface
type Provider interface {
	Name() string
	Model(ctx context.Context, id string) (*Model, error)
	Models(ctx context.Context) ([]*Model, error)
	Chat(ctx context.Context, req *ChatRequest) iter.Seq2[*ChatResponse, error]
}

// ChatResponse represents a streaming response from the chat API
type ChatResponse struct {
	Role       string    `json:"role,omitzero"`
	Content    string    `json:"content,omitzero"`  // Content chunk
	Thinking   string    `json:"thinking,omitzero"` // Thinking/reasoning content (if any)
	ToolCall   *ToolCall `json:"tool_call,omitzero"`
	ToolCallID string    `json:"tool_call_id,omitzero"` // For tool results, the ID of the tool call being responded to
	Usage      *Usage    `json:"usage,omitzero"`        // Token usage metadata (if available)
	Done       bool      `json:"done,omitzero"`         // True when response is complete
}

// Usage represents token usage for a single model response.
type Usage struct {
	InputTokens       int `json:"input_tokens,omitzero"`
	OutputTokens      int `json:"output_tokens,omitzero"`
	TotalTokens       int `json:"total_tokens,omitzero"`
	CachedInputTokens int `json:"cached_input_tokens,omitzero"`
	ReasoningTokens   int `json:"reasoning_tokens,omitzero"`
}

// Thinking represents the level of extended thinking/reasoning
type Thinking string

const (
	ThinkingNone   Thinking = "none"   // Disable thinking
	ThinkingLow    Thinking = "low"    // Low thinking budget
	ThinkingMedium Thinking = "medium" // Medium thinking budget
	ThinkingHigh   Thinking = "high"   // High thinking budget
)

type Option func(*Config)

type Config struct {
	Log *slog.Logger
	// Provider string
	Model    string
	Thinking Thinking
	Tools    []Tool
	Messages []*Message
	Schema   map[string]any
	MaxSteps int
}

// WithModel sets the model for the agent
func WithModel(model string) Option {
	return func(c *Config) {
		c.Model = model
	}
}

// WithThinking sets the extended thinking level.
// Supported values: ThinkingLow, ThinkingMedium, ThinkingHigh.
// Default is ThinkingMedium if not specified.
func WithThinking(level Thinking) Option {
	return func(c *Config) {
		c.Thinking = level
	}
}

// WithTool adds a tool to the agent
func WithTool(tools ...Tool) Option {
	return func(c *Config) {
		c.Tools = append(c.Tools, tools...)
	}
}

// WithMessages sets initial conversation history
func WithMessage(messages ...*Message) Option {
	return func(c *Config) {
		c.Messages = append(c.Messages, messages...)
	}
}

// WithSchema constrains the model response to the given JSON Schema.
func WithSchema(schema map[string]any) Option {
	return func(c *Config) {
		c.Schema = schema
	}
}

// WithMaxSteps sets the maximum number of steps in a turn
func WithMaxSteps(max int) Option {
	return func(c *Config) {
		c.MaxSteps = max
	}
}

// SystemMessage creates a system message
func SystemMessage(content string) *Message {
	return &Message{
		Role:    "system",
		Content: content,
	}
}

// UserMessage creates a user message
func UserMessage(content string) *Message {
	return &Message{
		Role:    "user",
		Content: content,
	}
}

// AssistantMessage creates an assistant message
func AssistantMessage(content string) *Message {
	return &Message{
		Role:    "assistant",
		Content: content,
	}
}

// Client manages providers
type Client struct {
	// log       *slog.Logger
	providers []Provider
}

// New creates a new Client
func New(providers ...Provider) *Client {
	return &Client{providers}
}

func (c *Client) findProvider(name string) (Provider, error) {
	for _, p := range c.providers {
		if p.Name() == name {
			return p, nil
		}
	}
	return nil, fmt.Errorf("llm: provider %q not found", name)
}

// Chat sends a chat request to the appropriate provider
func (c *Client) Chat(ctx context.Context, provider string, options ...Option) iter.Seq2[*ChatResponse, error] {
	return func(yield func(*ChatResponse, error) bool) {
		config := &Config{
			Thinking: ThinkingMedium,
		}
		for _, option := range options {
			option(config)
		}

		provider, err := c.findProvider(provider)
		if err != nil {
			yield(nil, err)
			return
		}

		toolbox := map[string]Tool{}
		for _, tool := range config.Tools {
			schema := tool.Schema()
			toolbox[schema.Function.Name] = tool
		}

		// Maintain internal state for this turn
		messages := append([]*Message{}, config.Messages...)

	turn:
		for steps := 0; steps < config.MaxSteps || config.MaxSteps == 0; steps++ {
			req := &ChatRequest{
				Model:    config.Model,
				Thinking: config.Thinking,
				Tools:    toolSchemas(config.Tools),
				Messages: messages,
				Schema:   config.Schema,
			}

			batch, ctx := batch.New[*Message](ctx)

			// Make a request to the LLM and stream back the response
			for res, err := range provider.Chat(ctx, req) {
				if err != nil {
					if !yield(res, err) {
						break turn
					}
					continue
				}

				// Save the message for this turn
				messages = append(messages, &Message{
					Role:     res.Role,
					Thinking: res.Thinking,
					Content:  res.Content,
					ToolCall: res.ToolCall,
				})

				// We've got a tool call to handle
				if res.ToolCall != nil {
					tool, ok := toolbox[res.ToolCall.Name]
					if !ok {
						if !yield(nil, fmt.Errorf("llm: unknown tool %q called by model", res.ToolCall.Name)) {
							break turn
						}
						continue
					}

					// Yield response back to caller
					if !yield(res, err) {
						break turn
					}

					// Run tool in a goroutine
					batch.Go(func() (*Message, error) {
						result, err := tool.Run(ctx, res.ToolCall.Arguments)
						if err != nil {
							// Return the error as a tool result message so the model can see
							// it and potentially recover
							return &Message{
								Role:       "tool",
								Content:    `{"error":` + strconv.Quote(err.Error()) + `}`,
								ToolCallID: res.ToolCall.ID,
							}, nil
						}
						return &Message{
							Role:       "tool",
							Content:    string(result),
							ToolCallID: res.ToolCall.ID,
						}, nil
					})
				}

				// Stop yielding further messages if we have tool calls to process
				if batch.Size() > 0 {
					continue
				}

				// Yield response back to caller
				if !yield(res, err) {
					break
				}
			}

			// Wait for tool calls to complete
			toolResults, err := batch.Wait()
			if err != nil {
				if !yield(nil, err) {
					break
				}
			}

			// If there are no tool results, we're done this turn
			if len(toolResults) == 0 {
				break turn
			}

			// Yield the tool results back to the caller
			for _, message := range toolResults {
				messages = append(messages, message)
				if !yield(&ChatResponse{
					Role:       message.Role,
					Thinking:   message.Thinking,
					Content:    message.Content,
					ToolCallID: message.ToolCallID,
				}, nil) {
					break turn
				}
			}
		}
	}
}

type ErrMultipleModels struct {
	Provider string
	Name     string
	Matches  []*Model
}

func (e *ErrMultipleModels) Error() string {
	var matchStr strings.Builder
	for _, m := range e.Matches {
		matchStr.WriteString(fmt.Sprintf("- Provider: %q, Model: %q\n", m.Provider, m.ID))
	}
	if e.Provider == "" {
		return fmt.Sprintf("llm: multiple models found for %q:\n%s", e.Name, matchStr.String())
	}
	return fmt.Sprintf("llm: multiple models found for %q from provider %q:\n%s", e.Name, e.Provider, matchStr.String())
}

func filterProviders(all []Provider, providers ...string) (filtered []Provider) {
	if len(providers) == 0 {
		return all
	}
	for _, p := range all {
		for _, name := range providers {
			if p.Name() == name {
				filtered = append(filtered, p)
			}
		}
	}
	return filtered
}

// Models returns a filtered list of available models
func (c *Client) Models(ctx context.Context, providers ...string) (models []*Model, err error) {
	eg, ctx := errgroup.WithContext(ctx)
	for _, provider := range filterProviders(c.providers, providers...) {
		eg.Go(func() error {
			m, err := provider.Models(ctx)
			if err != nil {
				return err
			}
			// TODO: dedupe
			models = append(models, m...)
			return nil
		})
	}
	if err := eg.Wait(); err != nil {
		return nil, err
	}
	sort.Slice(models, func(i, j int) bool {
		if models[i].Provider == models[j].Provider {
			return models[i].ID < models[j].ID
		}
		return models[i].Provider < models[j].Provider
	})
	return models, nil
}

func (c *Client) Model(ctx context.Context, provider, model string) (*Model, error) {
	p, err := c.findProvider(provider)
	if err != nil {
		return nil, err
	}
	return p.Model(ctx, model)
}
