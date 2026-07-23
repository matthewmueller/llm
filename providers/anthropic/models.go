package anthropic

import (
	"context"
	"fmt"
	"time"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/matthewmueller/llm"
)

// https://platform.claude.com/docs/en/about-claude/models/overview
var meta = map[string]*llm.ModelMeta{
	// Latest models
	"claude-fable-5":  model("Claude Fable 5", date(2026, time.January, 31), 1_000_000, 128_000, true),
	"claude-mythos-5": model("Claude Mythos 5", date(2026, time.January, 31), 1_000_000, 128_000, true),
	"claude-opus-4-8": model("Claude Opus 4.8", date(2026, time.January, 31), 1_000_000, 128_000, true),
	"claude-sonnet-5": model("Claude Sonnet 5", date(2026, time.January, 31), 1_000_000, 128_000, true),

	"claude-opus-4-7":           model("Claude Opus 4.7", date(2026, time.January, 31), 1_000_000, 128_000, true),
	"claude-opus-4-6":           model("Claude Opus 4.6", date(2025, time.May, 31), 1_000_000, 128_000, true),
	"claude-sonnet-4-6":         model("Claude Sonnet 4.6", date(2025, time.May, 31), 1_000_000, 64_000, true),
	"claude-haiku-4-5":          model("Claude Haiku 4.5", date(2025, time.February, 28), 200_000, 64_000, true),
	"claude-haiku-4-5-20251001": model("Claude Haiku 4.5", date(2025, time.February, 28), 200_000, 64_000, true),

	// Previous models that remain available
	"claude-sonnet-4-5":          model("Claude Sonnet 4.5", date(2025, time.January, 31), 200_000, 64_000, true),
	"claude-sonnet-4-5-20250929": model("Claude Sonnet 4.5", date(2025, time.January, 31), 200_000, 64_000, true),

	"claude-opus-4-5":          model("Claude Opus 4.5", date(2025, time.May, 31), 200_000, 64_000, true),
	"claude-opus-4-5-20251101": model("Claude Opus 4.5", date(2025, time.May, 31), 200_000, 64_000, true),

	"claude-opus-4-1":          model("Claude Opus 4.1", date(2025, time.January, 31), 200_000, 32_000, true),
	"claude-opus-4-1-20250805": model("Claude Opus 4.1", date(2025, time.January, 31), 200_000, 32_000, true),
}

func model(displayName string, knowledgeCutoff time.Time, contextWindow int, maxOutputTokens int, hasReasoning bool) *llm.ModelMeta {
	return &llm.ModelMeta{
		DisplayName:     displayName,
		KnowledgeCutoff: knowledgeCutoff,
		ContextWindow:   contextWindow,
		MaxOutputTokens: maxOutputTokens,
		HasReasoning:    hasReasoning,
	}
}

func date(year int, month time.Month, day int) time.Time {
	return time.Date(year, month, day, 0, 0, 0, 0, time.UTC)
}

// Model retrieves a specific model
func (c *Client) Model(ctx context.Context, id string) (*llm.Model, error) {
	m, err := c.ac.Models.Get(ctx, id, anthropic.ModelGetParams{})
	if err != nil {
		return nil, fmt.Errorf("anthropic: getting model %q: %w", id, err)
	}
	return &llm.Model{
		Provider: "anthropic",
		ID:       m.ID,
		Meta:     meta[m.ID],
	}, nil
}

// Models lists available models
func (c *Client) Models(ctx context.Context) (models []*llm.Model, err error) {
	acmodels, err := c.ac.Models.List(ctx, anthropic.ModelListParams{})
	if err != nil {
		return nil, fmt.Errorf("anthropic: listing models: %w", err)
	}
	for _, model := range acmodels.Data {
		models = append(models, &llm.Model{
			Provider: "anthropic",
			ID:       model.ID,
			Meta:     meta[model.ID],
		})
	}
	return models, nil
}
