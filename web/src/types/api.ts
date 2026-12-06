export type ChatRole = "CONTACT" | "WRITER";

export type ChatTurn = {
  role: ChatRole;
  bubbles: string[];
};

export type ChatRequest = {
  turns: ChatTurn[];
  model_id: string;
  temperature: number;
  top_p: number;
  max_new_tokens: number;
  seed?: number;
  intent: string;
  facts: string;
  system_prompt?: string;
  include_local_facts: boolean;
};

export type ChatResponse = {
  model_id: string;
  reply_bubbles: string[];
  raw_reply: string;
  tokens: number;
  stop: "EOS" | "token_limit";
  prompt_tokens: number;
  latency_ms: number;
  device: string;
};

export type CompareRequest = Omit<ChatRequest, "model_id"> & {
  model_ids?: string[];
};

export type CompareResponse = {
  seed: number;
  results: ChatResponse[];
};

export type ModelInfo = {
  model_id: string;
  label: string;
  description: string;
  available: boolean;
  sha256_short: string | null;
  stage?: string;
};

export type HealthResponse = {
  status: "ok";
  device: string;
  autocast: boolean;
  active_model: string | null;
  local_facts_enabled: boolean;
  default_model: string | null;
  auth_required?: boolean;
  models: ModelInfo[];
};

export type SessionResponse = {
  protected: boolean;
  authenticated: boolean;
  proxyConfigured: boolean;
};
