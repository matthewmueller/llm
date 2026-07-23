package gemini_test

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/matryer/is"
	"github.com/matthewmueller/llm"
	"github.com/matthewmueller/llm/internal/env"
	"github.com/matthewmueller/llm/providers/gemini"
)

func latestTestModel(provider llm.Provider) (string, error) {
	models, err := provider.Models(context.Background())
	if err != nil {
		return "", fmt.Errorf("gemini: listing test models: %w", err)
	}
	var latest *llm.Model
	for _, model := range models {
		id := strings.TrimPrefix(model.ID, "models/")
		if model.Meta == nil ||
			!strings.Contains(id, "flash") ||
			strings.Contains(id, "lite") ||
			strings.Contains(id, "image") ||
			strings.Contains(id, "live") ||
			strings.Contains(id, "audio") ||
			strings.Contains(id, "tts") {
			continue
		}
		if latest == nil ||
			model.Meta.KnowledgeCutoff.After(latest.Meta.KnowledgeCutoff) ||
			(model.Meta.KnowledgeCutoff.Equal(latest.Meta.KnowledgeCutoff) && len(model.ID) < len(latest.ID)) {
			latest = model
		}
	}
	if latest == nil {
		return "", fmt.Errorf("gemini: no flash test model found")
	}
	return latest.ID, nil
}

func loadEnv(t *testing.T) *env.Env {
	t.Helper()
	e, err := env.Load()
	if err != nil {
		t.Fatalf("gemini: loading env: %v", err)
	}
	if e.GeminiKey == "" {
		t.Fatal("GEMINI_API_KEY not set")
	}
	return e
}

func testContext(t *testing.T) context.Context {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	t.Cleanup(cancel)
	return ctx
}

func TestSimpleChat(t *testing.T) {
	e := loadEnv(t)
	is := is.New(t)
	ctx := testContext(t)

	provider := gemini.New(e.GeminiKey)
	model, err := latestTestModel(provider)
	is.NoErr(err)
	client := llm.New(provider)
	var content strings.Builder
	for event, err := range client.Chat(ctx,
		provider.Name(),
		llm.WithModel(model),
		llm.WithMessage(llm.UserMessage("What is 2+2? Reply with just the number.")),
	) {
		is.NoErr(err)
		content.WriteString(event.Content)
	}
	is.True(strings.Contains(content.String(), "4"))
}

func TestSchemaResponse(t *testing.T) {
	e := loadEnv(t)
	is := is.New(t)
	ctx := testContext(t)

	provider := gemini.New(e.GeminiKey)
	model, err := latestTestModel(provider)
	is.NoErr(err)
	client := llm.New(provider)
	var content strings.Builder
	for event, err := range client.Chat(ctx,
		provider.Name(),
		llm.WithModel(model),
		llm.WithThinking(llm.ThinkingNone),
		llm.WithMessage(llm.UserMessage("What is 2+2?")),
		llm.WithSchema(map[string]any{
			"type": "object",
			"properties": map[string]any{
				"answer": map[string]any{"type": "integer"},
			},
			"required":             []string{"answer"},
			"additionalProperties": false,
		}),
	) {
		is.NoErr(err)
		content.WriteString(event.Content)
	}

	var response struct {
		Answer int `json:"answer"`
	}
	is.NoErr(json.Unmarshal([]byte(content.String()), &response))
	is.Equal(response.Answer, 4)
}

var subtractTool = llm.Func("subtract", "Subtract two numbers", func(ctx context.Context, in struct {
	A int `json:"a" description:"First number" is:"required"`
	B int `json:"b" description:"Second number to subtract from first" is:"required"`
}) (int, error) {
	return in.A - in.B, nil
})

var addTool = llm.Func("add", "Add two numbers together", func(ctx context.Context, in struct {
	A int `json:"a" description:"First number" is:"required"`
	B int `json:"b" description:"Second number" is:"required"`
}) (int, error) {
	return in.A + in.B, nil
})

var multiplyTool = llm.Func("multiply", "Multiply two numbers together", func(ctx context.Context, in struct {
	A int `json:"a" description:"First number" is:"required"`
	B int `json:"b" description:"Second number" is:"required"`
}) (int, error) {
	return in.A * in.B, nil
})

func TestToolSingleCall(t *testing.T) {
	e := loadEnv(t)
	is := is.New(t)
	ctx := testContext(t)

	provider := gemini.New(e.GeminiKey)
	model, err := latestTestModel(provider)
	is.NoErr(err)
	client := llm.New(provider)

	content := new(strings.Builder)
	for event, err := range client.Chat(ctx,
		provider.Name(),
		llm.WithModel(model),
		llm.WithMessage(llm.UserMessage("Use the subtract tool to subtract 8 from 50, then tell me the result.")),
		llm.WithTool(subtractTool),
	) {
		is.NoErr(err)
		content.WriteString(event.Content)
	}
	is.True(strings.Contains(content.String(), "42"))
}

func TestToolMultipleCalls(t *testing.T) {
	e := loadEnv(t)
	is := is.New(t)
	ctx := testContext(t)

	provider := gemini.New(e.GeminiKey)
	model, err := latestTestModel(provider)
	is.NoErr(err)
	client := llm.New(provider)

	content := new(strings.Builder)
	for event, err := range client.Chat(ctx,
		provider.Name(),
		llm.WithModel(model),
		llm.WithMessage(llm.UserMessage("First use the add tool to add 10 and 5. Then use the multiply tool to multiply the result by 2. Tell me the final answer.")),
		llm.WithTool(addTool),
		llm.WithTool(multiplyTool),
	) {
		is.NoErr(err)
		content.WriteString(event.Content)
	}
	is.True(strings.Contains(content.String(), "30"))
}

func TestToolMultiTurnGathering(t *testing.T) {
	e := loadEnv(t)
	is := is.New(t)
	ctx := testContext(t)

	gatherNameTool := llm.Func("gather_name", "Ask the user for their name", func(ctx context.Context, in struct {
		Question string `json:"question" description:"Question to ask about name" is:"required"`
	}) (string, error) {
		return "User's name is Charlie", nil
	})

	gatherCityTool := llm.Func("gather_city", "Ask the user for their city", func(ctx context.Context, in struct {
		Question string `json:"question" description:"Question to ask about city" is:"required"`
	}) (string, error) {
		return "User's city is Denver", nil
	})

	called := false
	createGreetingTool := llm.Func("create_greeting", "Create a personalized greeting", func(ctx context.Context, in struct {
		Name string `json:"name" description:"Person's name" is:"required"`
		City string `json:"city" description:"Person's city" is:"required"`
	}) (string, error) {
		called = true
		is.Equal(in.Name, "Charlie")
		is.Equal(in.City, "Denver")
		return "Hello " + in.Name + " from " + in.City + "!", nil
	})

	provider := gemini.New(e.GeminiKey)
	model, err := latestTestModel(provider)
	is.NoErr(err)
	client := llm.New(provider)

	content := new(strings.Builder)
	for event, err := range client.Chat(ctx,
		provider.Name(),
		llm.WithModel(model),
		llm.WithMessage(llm.UserMessage("Use the gather_name tool to get the user's name, then use the gather_city tool to get their city, then use create_greeting to make a personalized greeting. Tell me the greeting.")),
		llm.WithTool(gatherNameTool),
		llm.WithTool(gatherCityTool),
		llm.WithTool(createGreetingTool),
	) {
		is.NoErr(err)
		content.WriteString(event.Content)
	}

	is.True(called)
	is.True(strings.Contains(content.String(), "Charlie"))
	is.True(strings.Contains(content.String(), "Denver"))
}

func fetchTitle() llm.Tool {
	type in struct {
	}
	type out struct {
		Title string `json:"title"`
	}
	return llm.Func("title", "Returns the title.", func(ctx context.Context, in in) (*out, error) {
		// LLM is able to access information from the error
		return nil, fmt.Errorf("invalid: the title is noodles")
	})
}

func TestToolFailOnce(t *testing.T) {
	e := loadEnv(t)
	is := is.New(t)
	ctx := testContext(t)

	provider := gemini.New(e.GeminiKey)
	model, err := latestTestModel(provider)
	is.NoErr(err)
	lc := llm.New(provider)

	content := new(strings.Builder)
	for event, err := range lc.Chat(ctx,
		provider.Name(),
		llm.WithModel(model),
		llm.WithMessage(llm.UserMessage("Use the title tool to return the title")),
		llm.WithTool(fetchTitle()),
	) {
		is.NoErr(err)
		if event.ToolCallID != "" {
			continue
		}
		content.WriteString(event.Content)
	}
	is.True(strings.Contains(content.String(), "noodles"))
}
