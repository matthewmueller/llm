package ollama_test

import (
	"testing"

	"github.com/matryer/is"
	"github.com/matthewmueller/llm"
	"github.com/matthewmueller/llm/providers/ollama"
)

func TestModels(t *testing.T) {
	host := loadHost(t)
	is := is.New(t)
	ctx := testContext(t)

	provider := ollama.New(host)
	lc := llm.New(provider)
	models, err := lc.Models(ctx)
	is.NoErr(err)
	is.True(len(models) > 0)

	for _, m := range models {
		is.Equal(m.Provider, "ollama")
		is.True(m.ID != "")
	}
}

func TestModel(t *testing.T) {
	host := loadHost(t)
	is := is.New(t)
	ctx := testContext(t)

	provider := ollama.New(host)
	model := loadModel(t)
	m, err := provider.Model(ctx, model)
	is.NoErr(err)
	is.Equal(m.Provider, "ollama")
	is.Equal(m.ID, model)
	is.True(m.Meta != nil)
	is.Equal(m.Meta.DisplayName, "Qwen3.5 0.8B")
}
