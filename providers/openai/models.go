package openai

import (
	"context"
	"fmt"
	"time"

	"github.com/matthewmueller/llm"
)

// https://developers.openai.com/api/docs/models
var meta = map[string]*llm.ModelMeta{
	// GPT-5.6
	"gpt-5.6":       model("GPT-5.6 Sol", date(2026, time.February, 16), 1_050_000, 128_000, true),
	"gpt-5.6-sol":   model("GPT-5.6 Sol", date(2026, time.February, 16), 1_050_000, 128_000, true),
	"gpt-5.6-terra": model("GPT-5.6 Terra", date(2026, time.February, 16), 1_050_000, 128_000, true),
	"gpt-5.6-luna":  model("GPT-5.6 Luna", date(2026, time.February, 16), 1_050_000, 128_000, true),

	// GPT-5.5
	"gpt-5.5":            model("GPT-5.5", date(2025, time.December, 1), 1_050_000, 128_000, true),
	"gpt-5.5-2026-04-23": model("GPT-5.5", date(2025, time.December, 1), 1_050_000, 128_000, true),

	// GPT-5.5 Pro
	"gpt-5.5-pro":            model("GPT-5.5 Pro", date(2025, time.December, 1), 1_050_000, 128_000, true),
	"gpt-5.5-pro-2026-04-23": model("GPT-5.5 Pro", date(2025, time.December, 1), 1_050_000, 128_000, true),

	// GPT-5.4
	"gpt-5.4":            model("GPT-5.4", date(2025, time.August, 31), 1_050_000, 128_000, true),
	"gpt-5.4-2026-03-05": model("GPT-5.4", date(2025, time.August, 31), 1_050_000, 128_000, true),

	// GPT-5.4 Pro
	"gpt-5.4-pro":            model("GPT-5.4 Pro", date(2025, time.August, 31), 1_050_000, 128_000, true),
	"gpt-5.4-pro-2026-03-05": model("GPT-5.4 Pro", date(2025, time.August, 31), 1_050_000, 128_000, true),

	// GPT-5.4 mini
	"gpt-5.4-mini":            model("GPT-5.4 mini", date(2025, time.August, 31), 400_000, 128_000, true),
	"gpt-5.4-mini-2026-03-17": model("GPT-5.4 mini", date(2025, time.August, 31), 400_000, 128_000, true),

	// GPT-5.4 nano
	"gpt-5.4-nano":            model("GPT-5.4 nano", date(2025, time.August, 31), 400_000, 128_000, true),
	"gpt-5.4-nano-2026-03-17": model("GPT-5.4 nano", date(2025, time.August, 31), 400_000, 128_000, true),

	// GPT-5.2
	"gpt-5.2":            model("GPT-5.2", date(2025, time.August, 31), 400_000, 128_000, true),
	"gpt-5.2-2025-12-11": model("GPT-5.2", date(2025, time.August, 31), 400_000, 128_000, true),

	// GPT-5 mini
	"gpt-5-mini":            model("GPT-5 mini", date(2024, time.May, 31), 400_000, 128_000, true),
	"gpt-5-mini-2025-08-07": model("GPT-5 mini", date(2024, time.May, 31), 400_000, 128_000, true),

	// GPT-5 nano
	"gpt-5-nano":            model("GPT-5 nano", date(2024, time.May, 31), 400_000, 128_000, true),
	"gpt-5-nano-2025-08-07": model("GPT-5 nano", date(2024, time.May, 31), 400_000, 128_000, true),

	// GPT-5.2 Pro
	"gpt-5.2-pro":            model("GPT-5.2 Pro", date(2025, time.August, 31), 400_000, 128_000, true),
	"gpt-5.2-pro-2025-12-11": model("GPT-5.2 Pro", date(2025, time.August, 31), 400_000, 128_000, true),

	// GPT-5
	"gpt-5":            model("GPT-5", date(2024, time.September, 30), 400_000, 128_000, true),
	"gpt-5-2025-08-07": model("GPT-5", date(2024, time.September, 30), 400_000, 128_000, true),

	// GPT-4.1
	"gpt-4.1":            model("GPT-4.1", date(2024, time.June, 1), 1_047_576, 32_768, false),
	"gpt-4.1-2025-04-14": model("GPT-4.1", date(2024, time.June, 1), 1_047_576, 32_768, false),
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
	m, err := c.oc.Models.Get(ctx, id)
	if err != nil {
		return nil, fmt.Errorf("openai: getting model %q: %w", id, err)
	}
	return &llm.Model{
		Provider: "openai",
		ID:       m.ID,
		Meta:     meta[m.ID],
	}, nil
}

// Models lists available models
func (c *Client) Models(ctx context.Context) ([]*llm.Model, error) {
	page, err := c.oc.Models.List(ctx)
	if err != nil {
		return nil, fmt.Errorf("openai: listing models: %w", err)
	}
	var models []*llm.Model
	for _, m := range page.Data {
		models = append(models, &llm.Model{
			Provider: "openai",
			ID:       m.ID,
			Meta:     meta[m.ID],
		})
	}
	return models, nil
}
