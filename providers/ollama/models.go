package ollama

import (
	"context"
	"fmt"
	"time"

	"github.com/matthewmueller/llm"
	ollama "github.com/ollama/ollama/api"
)

// https://ollama.com/library
var meta = map[string]*llm.ModelMeta{
	"glm-4.7-flash:latest": model("GLM-4.7-Flash", time.Time{}, 198_000, 0, true),
	"gpt-oss:latest":       model("GPT-OSS 20B", time.Time{}, 128_000, 0, true),
	"gpt-oss:20b":          model("GPT-OSS 20B", time.Time{}, 128_000, 0, true),
	"gpt-oss:120b":         model("GPT-OSS 120B", time.Time{}, 128_000, 0, true),
	"qwen3:32b":            model("Qwen3 32B", time.Time{}, 40_000, 0, true),
	"qwen3.5:0.8b":         model("Qwen3.5 0.8B", time.Time{}, 256_000, 0, true),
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

// Model retrieves a specific model
func (c *Client) Model(ctx context.Context, id string) (*llm.Model, error) {
	_, err := c.oc.Show(ctx, &ollama.ShowRequest{Model: id})
	if err != nil {
		return nil, fmt.Errorf("ollama: getting model %q: %w", id, err)
	}
	return &llm.Model{
		Provider: "ollama",
		ID:       id,
		Meta:     meta[id],
	}, nil
}

// Models lists available models
func (c *Client) Models(ctx context.Context) ([]*llm.Model, error) {
	res, err := c.oc.List(ctx)
	if err != nil {
		return nil, fmt.Errorf("ollama: listing models: %w", err)
	}

	models := make([]*llm.Model, len(res.Models))
	for i, m := range res.Models {
		models[i] = &llm.Model{
			Provider: "ollama",
			ID:       m.Model,
			Meta:     meta[m.Model],
		}
	}
	return models, nil
}
