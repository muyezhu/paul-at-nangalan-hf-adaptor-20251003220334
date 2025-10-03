package hf

import (
	"bytes"
	"encoding/json"
	"fmt"
	"github.com/paul-at-nangalan/errorhandler/handlers"
	"html"
	"io"
	"log"
	"net/http"
	"time"
)

type Role string

const (
	ROLE_SYSTEM Role = "system"
	ROLE_USER   Role = "user"
	ROLE_AGENT  Role = "assistant"
)

type Message struct {
	Role      string      `json:"role"`
	Content   string      `json:"content"`
	ToolCalls []ToolCall `json:"tool_calls,omitempty"`
}

type ToolCall struct {
	Type     string       `json:"type"`
	Function ToolFunction `json:"function"`
}

type ToolFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type AIRequest struct {
	Model    string    `json:"model"`
	Messages []Message `json:"messages"`
	Tools    []Tool    `json:"tools,omitempty"`
}

type AIFunction func(params map[string]any, hiddenParams map[string]any) (string, error)

type Tool struct {
	Type     string `json:"type"`
	Function struct {
		Name        string `json:"name"`
		Description string `json:"description"`
		Parameters  any    `json:"parameters"`
	} `json:"function"`
}

type ExtractResponse func(closer io.ReadCloser) (string, error)

type Adaptor struct {
	apiURL       string
	apiKey       string
	model        string
	baseinstruct string
	client       *http.Client
	extractresp  ExtractResponse
	maxretries   int
	functions    map[string]AIFunction
	tools        []Tool
}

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
		functions:    make(map[string]AIFunction),
		tools:        make([]Tool, 0),
	}
	if extractresp == nil {
		ad.extractresp = ad.RawExtracter
	}
	return ad
}

func (c *Adaptor) RegisterFunction(tool Tool, function AIFunction) {
	c.tools = append(c.tools, tool)
	c.functions[tool.Function.Name] = function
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

func (c *Adaptor) SendRequest(message string, hiddenParams map[string]any) (string, error) {
	return c.SendRequestWithHistory(message, []Message{}, hiddenParams)
}

func (c *Adaptor) SendRequestWithHistory(message string, history []Message, hiddenParams map[string]any) (string, error) {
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
	if len(c.tools) > 0 {
		reqData.Tools = c.tools
	}

	resp, err := c.sendWithRetry(reqData)
	handlers.PanicOnError(err)
	if resp == nil || resp.Body == nil {
		log.Panicln("Resp or resp body is nil ... this should never happen")
	}
	defer resp.Body.Close()

	/// Tee the body so we can read it twice
	bodyBytes, err := io.ReadAll(resp.Body)
	handlers.PanicOnError(err)
	resp.Body = io.NopCloser(bytes.NewBuffer(bodyBytes))

	// Attempt to handle as a tool call first
	var toolCallResp Response
	if err := json.Unmarshal(bodyBytes, &toolCallResp); err == nil {
		if len(toolCallResp.Choices) > 0 && len(toolCallResp.Choices[0].Message.ToolCalls) > 0 {
			toolCall := toolCallResp.Choices[0].Message.ToolCalls[0]
			if function, ok := c.functions[toolCall.Function.Name]; ok {
				var params map[string]any
				err := json.Unmarshal([]byte(toolCall.Function.Arguments), &params)
				handlers.PanicOnError(err)
				return function(params, hiddenParams)
			}
		}
	}

	// Fallback to the original extractor
	return c.extractresp(io.NopCloser(bytes.NewBuffer(bodyBytes)))
}

type Response struct {
	Object            string `json:"object"`
	Id                string `json:"id"`
	Created           int    `json:"created"`
	Model             string `json:"model"`
	SystemFingerprint string `json:"system_fingerprint"`
	Choices           []struct {
		Index   int `json:"index"`
		Message Message `json:"message"`
		Logprobs     interface{} `json:"logprobs"`
		FinishReason string      `json:"finish_reason"`
	} `json:"choices"`
	Usage struct {
		PromptTokens     int `json:"prompt_tokens"`
		CompletionTokens int `json:"completion_tokens"`
		TotalTokens      int `json:"total_tokens"`
	} `json:"usage"`
}

// Extract the content field from the first message _only_
func OpenAIJsonExtractor(reader io.ReadCloser) (string, error) {
	var resp Response
	if err := json.NewDecoder(reader).Decode(&resp); err != nil {
		return "", fmt.Errorf("failed to decode response: %w", err)
	}

	if len(resp.Choices) > 0 && resp.Choices[0].Message.Content != "" {
		return resp.Choices[0].Message.Content, nil
	}

	// If there's no direct content, it might be a tool call that wasn't handled
	// upstream, so we should indicate that something was returned but not in the
	// expected text format.
	if len(resp.Choices) > 0 && len(resp.Choices[0].Message.ToolCalls) > 0 {
		return "", fmt.Errorf("unhandled tool call in response")
	}

	return "", fmt.Errorf("no content found in response")
}

func (c *Adaptor) RawExtracter(reader io.ReadCloser) (string, error) {
	data, err := io.ReadAll(reader)
	if err != nil {
		return "", err
	}
	fmt.Println("Resp: ", string(data))
	return string(data), nil
}
