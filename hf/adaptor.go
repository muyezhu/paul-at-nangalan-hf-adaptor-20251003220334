package hf

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/paul-at-nangalan/errorhandler/handlers"
	"html"
	"io"
	"log"
	"net/http"
	"strings"
	"time"
)

type Role string

const (
	ROLE_SYSTEM Role = "system"
	ROLE_USER   Role = "user"
	ROLE_AGENT  Role = "assistant"
)

type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type AIRequest struct {
	Model    string    `json:"model"`
	Messages []Message `json:"messages"`
	Tools    []Tool    `json:"tools,omitempty"`
}

type ExtractResponse func(closer io.ReadCloser) (string, error)
type Adaptor struct {
	apiURL        string
	apiKey        string
	model         string
	baseinstruct  string
	client        *http.Client
	extractresp   ExtractResponse
	maxretries    int
	functions     map[string]registeredFunction
	functionOrder []string
}

type Tool struct {
	Type        string         `json:"type"`
	Name        string         `json:"name"`
	Description string         `json:"description,omitempty"`
	Parameters  map[string]any `json:"parameters,omitempty"`
}

type registeredFunction struct {
	definition Tool
	handler    FunctionHandler
}

type FunctionDefinition struct {
	Name        string
	Description string
	Parameters  map[string]any
}

type FunctionHandler func(params map[string]any, hidden map[string]any) (string, error)

/*
* extractresp can be nil, in which case the default extractor function (which simply extracts everything to a string)
*  will be used
* model should be the model type (which can be found somewhere on HF), e.g. tgi for text generation type models
 */
func NewAdaptor(apiurl, apikey, model string, baseinstructions string,
	extractresp ExtractResponse, maxretries int) *Adaptor {

	ad := &Adaptor{
		apiURL:       apiurl,
		apiKey:       apikey,
		client:       &http.Client{},
		extractresp:  extractresp,
		model:        model,
		baseinstruct: baseinstructions,
		maxretries:   maxretries,
		functions:    make(map[string]registeredFunction),
	}
	if extractresp == nil {
		ad.extractresp = ad.RawExtracter
	}
	return ad
}

// RegisterFunction adds a callable function that can be invoked by the AI model via a
// tool call. The function definition is sent to the model, while the handler is executed
// locally when the model triggers the function. The handler receives a map of arguments
// provided by the model and a hidden map supplied by the caller for each request.
func (c *Adaptor) RegisterFunction(def FunctionDefinition, handler FunctionHandler) error {
	if strings.TrimSpace(def.Name) == "" {
		return errors.New("function name must be provided")
	}
	if handler == nil {
		return errors.New("function handler must be provided")
	}

	if c.functions == nil {
		c.functions = make(map[string]registeredFunction)
	}

	if _, exists := c.functions[def.Name]; !exists {
		c.functionOrder = append(c.functionOrder, def.Name)
	}

	definition := Tool{
		Type:        "function",
		Name:        def.Name,
		Description: def.Description,
	}
	if def.Parameters != nil {
		definition.Parameters = cloneMap(def.Parameters)
	}

	c.functions[def.Name] = registeredFunction{
		definition: definition,
		handler:    handler,
	}

	return nil
}

func (c *Adaptor) sendWithRetry(reqData any) (*http.Response, error) {
	for i := 0; i < c.maxretries; i++ {
		body := &bytes.Buffer{}
		err := json.NewEncoder(body).Encode(reqData)
		handlers.PanicOnError(err)

		//fmt.Println("Calling agent with ", c.apiURL, " and key ", c.apiKey)
		req, err := http.NewRequest(http.MethodPost, c.apiURL, body)
		if err != nil {
			return nil, fmt.Errorf("error creating request: %w", err)
		}

		req.Header.Set("Accept", "application/json")
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Authorization", "Bearer "+c.apiKey)

		resp, err := c.client.Do(req)

		if err != nil {
			return nil, fmt.Errorf("error sending request: %w", err)
		}
		/// retry
		if resp.StatusCode == 503 {
			fmt.Println("Status code 503 - service not ready - sleeping for 30 seconds with max ", c.maxretries, " retries")
			resp.Body.Close()
			time.Sleep(30 * time.Second)
			continue
		}
		if resp.StatusCode != http.StatusOK {
			errmsg, err := io.ReadAll(resp.Body)
			log.Println("Error: ", string(errmsg), " err ", err)
			if resp.Body != nil {
				resp.Body.Close()
			}
			return nil, fmt.Errorf("API request failed with status %d", resp.StatusCode)
		}

		return resp, nil
	}
	return nil, fmt.Errorf("Num retries exceeded")
}

func (c *Adaptor) SendRequest(message string) (string, error) {
	return c.SendRequestWithHistoryAndHidden(message, []Message{}, nil)
}

func (c *Adaptor) SendRequestWithHistory(message string, history []Message) (string, error) {
	return c.SendRequestWithHistoryAndHidden(message, history, nil)
}

// SendRequestWithHistoryAndHidden sends a request to the model, optionally providing
// additional hidden parameters that will be forwarded to any function handlers invoked
// by the model.
func (c *Adaptor) SendRequestWithHistoryAndHidden(message string, history []Message,
	hidden map[string]any) (string, error) {

	messages := make([]Message, 0, len(history)+2)

	messages = append(messages, Message{
		Role: string(ROLE_SYSTEM), Content: html.UnescapeString(c.baseinstruct),
	})
	messages = append(messages, history...)
	messages = append(messages, Message{
		Role: string(ROLE_USER), Content: html.UnescapeString(message),
	})
	reqData := AIRequest{
		Model:    c.model,
		Messages: messages,
	}

	if len(c.functionOrder) > 0 {
		reqData.Tools = c.registeredTools()
	}

	resp, err := c.sendWithRetry(reqData)
	handlers.PanicOnError(err)
	if resp == nil || resp.Body == nil {
		log.Panicln("Resp or resp body is nil ... this should never happen")
	}
	defer resp.Body.Close()

	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", err
	}

	if len(data) == 0 {
		return "", nil
	}

	if len(c.functionOrder) > 0 {
		call, err := extractFunctionCall(data)
		if err != nil {
			return "", err
		}
		if call != nil {
			handler, ok := c.functions[call.Name]
			if !ok {
				return "", fmt.Errorf("no handler registered for function %s", call.Name)
			}
			return handler.handler(call.Arguments, hidden)
		}
	}

	return c.extractresp(io.NopCloser(bytes.NewReader(data)))
}

func (c *Adaptor) registeredTools() []Tool {
	if len(c.functionOrder) == 0 {
		return nil
	}

	tools := make([]Tool, 0, len(c.functionOrder))
	for _, name := range c.functionOrder {
		if fn, ok := c.functions[name]; ok {
			tool := fn.definition
			if tool.Parameters != nil {
				tool.Parameters = cloneMap(tool.Parameters)
			}
			tools = append(tools, tool)
		}
	}
	return tools
}

type functionCallPayload struct {
	Name      string
	Arguments map[string]any
}

func extractFunctionCall(data []byte) (*functionCallPayload, error) {
	var payload any
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	if err := dec.Decode(&payload); err != nil {
		return nil, err
	}

	return findFunctionCall(payload)
}

func findFunctionCall(value any) (*functionCallPayload, error) {
	switch typed := value.(type) {
	case map[string]any:
		if fcRaw, ok := typed["function_call"]; ok {
			if fcMap, ok := fcRaw.(map[string]any); ok {
				return buildFunctionCall(fcMap)
			}
		}

		if toolCallsRaw, ok := typed["tool_calls"]; ok {
			if arr, ok := toolCallsRaw.([]any); ok {
				for _, item := range arr {
					fc, err := findFunctionCall(item)
					if err != nil {
						return nil, err
					}
					if fc != nil {
						return fc, nil
					}
				}
			}
		}

		if typ, ok := typed["type"].(string); ok {
			switch typ {
			case "function_call":
				return buildFunctionCall(typed)
			case "function":
				if fnRaw, ok := typed["function"].(map[string]any); ok {
					return buildFunctionCall(fnRaw)
				}
			}
		}

		if fnRaw, ok := typed["function"].(map[string]any); ok {
			if fn, err := buildFunctionCall(fnRaw); err != nil {
				return nil, err
			} else if fn != nil {
				return fn, nil
			}
		}

		for _, v := range typed {
			fc, err := findFunctionCall(v)
			if err != nil {
				return nil, err
			}
			if fc != nil {
				return fc, nil
			}
		}
	case []any:
		for _, item := range typed {
			fc, err := findFunctionCall(item)
			if err != nil {
				return nil, err
			}
			if fc != nil {
				return fc, nil
			}
		}
	}
	return nil, nil
}

func buildFunctionCall(data map[string]any) (*functionCallPayload, error) {
	if data == nil {
		return nil, nil
	}

	name, _ := data["name"].(string)
	if strings.TrimSpace(name) == "" {
		return nil, nil
	}

	arguments := map[string]any{}
	if argsRaw, ok := data["arguments"]; ok {
		switch typed := argsRaw.(type) {
		case string:
			parsed, err := parseArgumentString(typed)
			if err != nil {
				return nil, err
			}
			arguments = parsed
		case map[string]any:
			arguments = typed
		default:
			bytesArgs, err := json.Marshal(typed)
			if err != nil {
				return nil, err
			}
			parsed, err := parseArgumentString(string(bytesArgs))
			if err != nil {
				return nil, err
			}
			arguments = parsed
		}
	}

	return &functionCallPayload{
		Name:      name,
		Arguments: arguments,
	}, nil
}

func parseArgumentString(input string) (map[string]any, error) {
	trimmed := strings.TrimSpace(input)
	if trimmed == "" || strings.EqualFold(trimmed, "null") {
		return map[string]any{}, nil
	}

	result := map[string]any{}
	if err := json.Unmarshal([]byte(trimmed), &result); err != nil {
		return nil, fmt.Errorf("unable to parse function arguments: %w", err)
	}
	return result, nil
}

func cloneMap(input map[string]any) map[string]any {
	if input == nil {
		return nil
	}

	cloned := make(map[string]any, len(input))
	for k, v := range input {
		cloned[k] = v
	}
	return cloned
}

type Response struct {
	Object            string `json:"object"`
	Id                string `json:"id"`
	Created           int    `json:"created"`
	Model             string `json:"model"`
	SystemFingerprint string `json:"system_fingerprint"`
	Choices           []struct {
		Index   int `json:"index"`
		Message struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"message"`
		Logprobs     interface{} `json:"logprobs"`
		FinishReason string      `json:"finish_reason"`
	} `json:"choices"`
	Usage struct {
		PromptTokens     int `json:"prompt_tokens"`
		CompletionTokens int `json:"completion_tokens"`
		TotalTokens      int `json:"total_tokens"`
	} `json:"usage"`
}

// // Extract the content field from the first message _only_
func OpenAIJsonExtractor(reader io.ReadCloser) (string, error) {
	dec := json.NewDecoder(reader)
	resp := Response{}
	err := dec.Decode(&resp)
	if err != nil {
		return "", err
	}
	if len(resp.Choices) > 0 {
		return resp.Choices[0].Message.Content, nil
	}
	return "", nil
}

func (c *Adaptor) RawExtracter(reader io.ReadCloser) (string, error) {
	data, err := io.ReadAll(reader)
	if err != nil {
		return "", err
	}
	fmt.Println("Resp: ", string(data))
	return string(data), nil
}
