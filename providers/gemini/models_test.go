package gemini_test

import (
	"testing"

	"github.com/matryer/is"
	"github.com/matthewmueller/llm/providers/gemini"
)

func TestModels(t *testing.T) {
	e := loadEnv(t)
	is := is.New(t)
	ctx := testContext(t)

	provider := gemini.New(e.GeminiKey)
	models, err := provider.Models(ctx)
	is.NoErr(err)
	is.True(len(models) > 0)

	for _, m := range models {
		is.Equal(m.Provider, "gemini")
		is.True(m.ID != "")
	}
}

func TestModel(t *testing.T) {
	e := loadEnv(t)
	is := is.New(t)
	ctx := testContext(t)

	provider := gemini.New(e.GeminiKey)
	model, err := latestTestModel(provider)
	is.NoErr(err)
	m, err := provider.Model(ctx, model)
	is.NoErr(err)
	is.Equal(m.Provider, "gemini")
	is.True(m.ID == model || m.ID == "models/"+model)
	is.True(m.Meta != nil)
	is.Equal(m.Meta.DisplayName, "Gemini 3.6 Flash")
}
