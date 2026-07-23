package gemini

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/matthewmueller/llm"
)

// https://ai.google.dev/gemini-api/docs/models
var meta = map[string]*llm.ModelMeta{
	// Gemini 3 text models
	"gemini-3.6-flash":                   model("Gemini 3.6 Flash", date(2026, time.March, 31), 1_048_576, 65_536, true),
	"gemini-3.5-flash":                   model("Gemini 3.5 Flash", date(2025, time.January, 31), 1_048_576, 65_536, true),
	"gemini-3.5-flash-lite":              model("Gemini 3.5 Flash-Lite", date(2026, time.March, 31), 1_048_576, 65_536, true),
	"gemini-3.1-flash-lite":              model("Gemini 3.1 Flash-Lite", date(2025, time.January, 31), 1_048_576, 65_536, true),
	"gemini-3.1-pro-preview":             model("Gemini 3.1 Pro Preview", date(2025, time.January, 31), 1_048_576, 65_536, true),
	"gemini-3.1-pro-preview-customtools": model("Gemini 3.1 Pro Preview", date(2025, time.January, 31), 1_048_576, 65_536, true),
	"gemini-3-flash-preview":             model("Gemini 3 Flash Preview", date(2025, time.January, 31), 1_048_576, 65_536, true),
	"gemini-flash-latest":                model("Gemini 3.5 Flash", date(2025, time.January, 31), 1_048_576, 65_536, true),
	"gemini-pro-latest":                  model("Gemini 3.1 Pro Preview", date(2025, time.January, 31), 1_048_576, 65_536, true),
	"gemini-3-pro-preview":               model("Gemini 3.1 Pro Preview", date(2025, time.January, 31), 1_048_576, 65_536, true),

	// Gemini 3 image models
	"gemini-3.1-flash-image":      model("Gemini 3.1 Flash Image", date(2025, time.January, 31), 131_072, 32_768, true),
	"gemini-3.1-flash-lite-image": model("Gemini 3.1 Flash-Lite Image", date(2025, time.January, 31), 65_536, 4_096, true),
	"gemini-3-pro-image":          model("Gemini 3 Pro Image", date(2025, time.January, 31), 65_536, 32_768, true),

	// Gemini 3 audio and live models
	"gemini-3.1-flash-live-preview":     model("Gemini 3.1 Flash Live Preview", date(2025, time.January, 31), 131_072, 65_536, true),
	"gemini-3.1-flash-tts-preview":      model("Gemini 3.1 Flash TTS Preview", time.Time{}, 8_192, 16_384, false),
	"gemini-3.5-live-translate-preview": model("Gemini 3.5 Live Translate Preview", time.Time{}, 131_072, 65_536, false),

	// Gemini 2.5 models
	"gemini-2.5-flash":                              model("Gemini 2.5 Flash", date(2025, time.January, 31), 1_048_576, 65_536, true),
	"gemini-2.5-flash-image":                        model("Gemini 2.5 Flash Image", date(2025, time.June, 30), 65_536, 32_768, false),
	"gemini-2.5-flash-native-audio-preview-12-2025": model("Gemini 2.5 Flash Live Preview", date(2025, time.January, 31), 131_072, 8_192, true),
	"gemini-2.5-flash-preview-tts":                  model("Gemini 2.5 Flash TTS Preview", time.Time{}, 8_192, 16_384, false),
	"gemini-2.5-flash-lite":                         model("Gemini 2.5 Flash-Lite", date(2025, time.January, 31), 1_048_576, 65_536, true),
	"gemini-2.5-pro":                                model("Gemini 2.5 Pro", date(2025, time.January, 31), 1_048_576, 65_536, true),
	"gemini-2.5-pro-preview-tts":                    model("Gemini 2.5 Pro TTS Preview", time.Time{}, 8_192, 16_384, false),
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

func lookupMeta(id string) *llm.ModelMeta {
	if m := meta[id]; m != nil {
		return m
	}
	if after, ok := strings.CutPrefix(id, "models/"); ok {
		return meta[after]
	}
	return nil
}

// Model retrieves a specific model
func (c *Client) Model(ctx context.Context, id string) (*llm.Model, error) {
	m, err := c.gc.Models.Get(ctx, id, nil)
	if err != nil {
		return nil, fmt.Errorf("gemini: getting model %q: %w", id, err)
	}
	return &llm.Model{
		Provider: "gemini",
		ID:       m.Name,
		Meta:     lookupMeta(m.Name),
	}, nil
}

// Models lists available models
func (c *Client) Models(ctx context.Context) (models []*llm.Model, err error) {
	for model, err := range c.gc.Models.All(ctx) {
		if err != nil {
			return nil, fmt.Errorf("gemini: listing models: %w", err)
		}
		models = append(models, &llm.Model{
			Provider: "gemini",
			ID:       model.Name,
			Meta:     lookupMeta(model.Name),
		})
	}
	return models, nil
}
