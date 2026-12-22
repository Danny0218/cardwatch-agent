variable "project_id" {
  description = "Google Cloud project ID for optional production deployment."
  type        = string
}

variable "region" {
  description = "Primary regional location for Cloud Run, Pub/Sub, Cloud SQL, and Agent Engine."
  type        = string
  default     = "us-central1"
}

variable "vertex_model_location" {
  description = "Vertex AI endpoint location for Gemini inference (e.g. 'global' for Gemini 3 models)."
  type        = string
  default     = "global"
}

variable "container_image" {
  description = "Container image URI built from the root Dockerfile."
  type        = string
}

variable "poll_schedule" {
  description = "Cron schedule for periodic category polling via Cloud Scheduler."
  type        = string
  default     = "*/5 * * * *"
}

variable "hitl_threshold_usd" {
  description = "Price threshold above which alerts require Human-in-the-Loop approval."
  type        = number
  default     = 500
}

variable "agent_engine_id" {
  description = "Optional Vertex AI Agent Engine ID for managed Sessions and Memory Bank."
  type        = string
  default     = ""
}

variable "storage_backend" {
  description = "Storage backend: 'sqlite' (Cloud SQL / local via SQLAlchemy) or 'vertex_agent_engine'."
  type        = string
  default     = "sqlite"
}

variable "db_tier" {
  description = "Cloud SQL machine tier (default db-g1-small supports 50 max connections for bounded Cloud Run pools)."
  type        = string
  default     = "db-g1-small"
}

variable "db_deletion_protection" {
  description = "Protect Cloud SQL state instance from accidental deletion in production."
  type        = bool
  default     = true
}

variable "db_url_secret_id" {
  description = "Secret Manager ID holding the full SQLAlchemy DB URL (postgresql+asyncpg://cardwatch_app:PASS@/cardwatch?host=/cloudsql/<CONN>)."
  type        = string
  default     = "cardwatch-db-url"
}

variable "db_private_network" {
  description = "Optional VPC network self-link for Cloud SQL private IP. When empty, Cloud Run connects via Cloud SQL Auth Proxy with zero authorized public networks."
  type        = string
  default     = ""
}

variable "vpc_subnetwork" {
  description = "Optional VPC subnetwork name/self-link used with Direct VPC egress when db_private_network is set."
  type        = string
  default     = ""
}

variable "cloud_run_ingress" {
  description = "Cloud Run ingress policy (defaults to internal-only, allowing same-project Pub/Sub push & internal IAM callers)."
  type        = string
  default     = "INGRESS_TRAFFIC_INTERNAL_ONLY"
}

variable "max_instances" {
  description = "Maximum Cloud Run container instances (bounded to keep total DB pool connections well under Cloud SQL max_connections)."
  type        = number
  default     = 3
}
