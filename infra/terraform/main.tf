terraform {
  required_version = ">= 1.6.0"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 5.30"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.6"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

data "google_project" "current" {
  project_id = var.project_id
}

# 1. Dedicated least-privilege runtime & Pub/Sub invoker Service Accounts
resource "google_service_account" "cardwatch_runner" {
  account_id   = "cardwatch-agent-runner"
  display_name = "CardWatch Monitoring Agent Runtime SA"
}

resource "google_service_account" "pubsub_invoker" {
  account_id   = "cardwatch-pubsub-invoker"
  display_name = "CardWatch Pub/Sub Push Invoker SA"
}

locals {
  runner_roles = [
    "roles/aiplatform.user",
    "roles/cloudtrace.agent",
    "roles/logging.logWriter",
    "roles/cloudsql.client",
  ]
  pubsub_service_agent = "serviceAccount:service-${data.google_project.current.number}@gcp-sa-pubsub.iam.gserviceaccount.com"
}

resource "google_project_iam_member" "runner_iam" {
  for_each = toset(local.runner_roles)
  project  = var.project_id
  role     = each.value
  member   = "serviceAccount:${google_service_account.cardwatch_runner.email}"
}

# 2. Secret Manager secrets (per-secret least-privilege IAM).
#    Note: `db_url` version is populated automatically below from `random_password`.
#    `webhook_url` and `marketplace_base_url` are external operator secrets; add their
#    initial `latest` versions out-of-band (two-step apply or `gcloud secrets versions add`)
#    before creating the Cloud Run revision if using an uninitialized project.
#    Use an encrypted remote Terraform backend (e.g. GCS with CMEK) since `db_url_v1`
#    stores the generated database URL in Terraform state.
resource "google_secret_manager_secret" "webhook_url" {
  secret_id = "cardwatch-webhook-url"
  replication {
    auto {}
  }
}

resource "google_secret_manager_secret" "marketplace_base_url" {
  secret_id = "cardwatch-marketplace-base-url"
  replication {
    auto {}
  }
}

resource "google_secret_manager_secret" "db_url" {
  secret_id = var.db_url_secret_id
  replication {
    auto {}
  }
}

resource "google_secret_manager_secret" "resume_token" {
  secret_id = "cardwatch-resume-token"
  replication {
    auto {}
  }
}

resource "random_password" "resume_token" {
  length  = 40
  special = false
}

resource "google_secret_manager_secret_version" "resume_token_v1" {
  secret      = google_secret_manager_secret.resume_token.id
  secret_data = random_password.resume_token.result
}

resource "google_secret_manager_secret_iam_member" "webhook_access" {
  secret_id = google_secret_manager_secret.webhook_url.id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.cardwatch_runner.email}"
}

resource "google_secret_manager_secret_iam_member" "marketplace_url_access" {
  secret_id = google_secret_manager_secret.marketplace_base_url.id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.cardwatch_runner.email}"
}

resource "google_secret_manager_secret_iam_member" "db_url_access" {
  secret_id = google_secret_manager_secret.db_url.id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.cardwatch_runner.email}"
}

resource "google_secret_manager_secret_iam_member" "resume_token_access" {
  secret_id = google_secret_manager_secret.resume_token.id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.cardwatch_runner.email}"
}

# 3. Persistent Cloud SQL (PostgreSQL) backing sessions, DedupStore, and AsyncMemoryPipeline
resource "random_password" "db_password" {
  length  = 32
  special = false
}

resource "google_sql_database_instance" "cardwatch_state" {
  name             = "cardwatch-state-pg"
  database_version = "POSTGRES_15"
  region           = var.region

  settings {
    tier = var.db_tier
    backup_configuration {
      enabled = true
    }
    ip_configuration {
      # When `db_private_network` is omitted, no `authorized_networks` are granted;
      # Cloud Run connects exclusively via the encrypted Cloud SQL Auth Proxy Unix socket.
      ipv4_enabled    = var.db_private_network == ""
      private_network = var.db_private_network != "" ? var.db_private_network : null
      ssl_mode        = "ENCRYPTED_ONLY"
    }
  }

  deletion_protection = var.db_deletion_protection
}

resource "google_sql_database" "cardwatch_db" {
  name     = "cardwatch"
  instance = google_sql_database_instance.cardwatch_state.name
}

resource "google_sql_user" "cardwatch_user" {
  name     = "cardwatch_app"
  instance = google_sql_database_instance.cardwatch_state.name
  type     = "BUILT_IN"
  password = random_password.db_password.result
}

resource "google_secret_manager_secret_version" "db_url_v1" {
  secret      = google_secret_manager_secret.db_url.id
  secret_data = "postgresql+asyncpg://${google_sql_user.cardwatch_user.name}:${random_password.db_password.result}@/${google_sql_database.cardwatch_db.name}?host=/cloudsql/${google_sql_database_instance.cardwatch_state.connection_name}"
}

# 4. Cloud Run v2 Service hosting FastAPI (`cardwatch.server:api`)
resource "google_cloud_run_v2_service" "cardwatch_service" {
  name     = "cardwatch-agent"
  location = var.region
  ingress  = var.cloud_run_ingress

  template {
    service_account = google_service_account.cardwatch_runner.email
    timeout         = "600s"

    scaling {
      min_instance_count = 0
      max_instance_count = var.max_instances
    }

    dynamic "vpc_access" {
      for_each = var.db_private_network != "" ? [1] : []
      content {
        egress = "PRIVATE_RANGES_ONLY"
        network_interfaces {
          network    = var.db_private_network
          subnetwork = var.vpc_subnetwork != "" ? var.vpc_subnetwork : null
        }
      }
    }

    volumes {
      name = "cloudsql"
      cloud_sql_instance {
        instances = [google_sql_database_instance.cardwatch_state.connection_name]
      }
    }

    containers {
      image = var.container_image

      ports {
        container_port = 8080
      }

      startup_probe {
        http_get {
          path = "/healthz"
          port = 8080
        }
      }

      liveness_probe {
        http_get {
          path = "/healthz"
          port = 8080
        }
      }

      volume_mounts {
        name       = "cloudsql"
        mount_path = "/cloudsql"
      }

      env {
        name  = "CARDWATCH_ENV"
        value = "production"
      }
      env {
        name  = "CARD_MARKETPLACE_PROVIDER"
        value = "http_json"
      }
      env {
        name  = "CARDWATCH_MODEL_BACKEND"
        value = "vertexai"
      }
      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project_id
      }
      env {
        name  = "GOOGLE_CLOUD_LOCATION"
        value = var.vertex_model_location
      }
      env {
        name  = "CARDWATCH_AGENT_ENGINE_LOCATION"
        value = var.region
      }
      env {
        name  = "CARDWATCH_AGENT_ENGINE_ID"
        value = var.agent_engine_id
      }
      env {
        name  = "CARDWATCH_STORAGE_BACKEND"
        value = var.storage_backend
      }
      env {
        name  = "CARDWATCH_SECRET_BACKEND"
        value = "gcp_secret_manager"
      }
      env {
        name  = "CARDWATCH_WEBHOOK_SECRET_NAME"
        value = google_secret_manager_secret.webhook_url.secret_id
      }
      env {
        name  = "CARDWATCH_RESUME_TOKEN_SECRET_NAME"
        value = google_secret_manager_secret.resume_token.secret_id
      }
      env {
        name  = "CARDWATCH_TRACE_EXPORTER"
        value = "gcp_cloud_trace"
      }
      env {
        name  = "OTEL_SEMCONV_STABILITY_OPT_IN"
        value = "gen_ai_latest_experimental"
      }
      env {
        name  = "CARDWATCH_HITL_THRESHOLD_USD"
        value = tostring(var.hitl_threshold_usd)
      }
      env {
        name = "CARD_MARKETPLACE_BASE_URL"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.marketplace_base_url.secret_id
            version = "latest"
          }
        }
      }
      env {
        name = "CARDWATCH_SESSION_DB_URL"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.db_url.secret_id
            version = "latest"
          }
        }
      }
      env {
        name = "CARDWATCH_DEDUP_DB_URL"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.db_url.secret_id
            version = "latest"
          }
        }
      }
      env {
        name = "CARDWATCH_MEMORY_DB_URL"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.db_url.secret_id
            version = "latest"
          }
        }
      }
    }
  }

  depends_on = [
    google_secret_manager_secret_iam_member.webhook_access,
    google_secret_manager_secret_iam_member.marketplace_url_access,
    google_secret_manager_secret_iam_member.db_url_access,
    google_secret_manager_secret_iam_member.resume_token_access,
    google_secret_manager_secret_version.db_url_v1,
    google_secret_manager_secret_version.resume_token_v1,
    google_project_iam_member.runner_iam,
  ]
}

resource "google_cloud_run_v2_service_iam_member" "allow_pubsub_invoke" {
  name     = google_cloud_run_v2_service.cardwatch_service.name
  location = google_cloud_run_v2_service.cardwatch_service.location
  role     = "roles/run.invoker"
  member   = "serviceAccount:${google_service_account.pubsub_invoker.email}"
}

# 5. Pub/Sub topic + OIDC Push Subscription + Dead-Letter Topic + Cloud Scheduler
resource "google_pubsub_topic" "poll_triggers" {
  name = "cardwatch-poll-triggers"
}

resource "google_pubsub_topic" "poll_dead_letter" {
  name = "cardwatch-poll-dead-letter"
}

resource "google_service_account_iam_member" "pubsub_token_creator" {
  service_account_id = google_service_account.pubsub_invoker.name
  role               = "roles/iam.serviceAccountTokenCreator"
  member             = local.pubsub_service_agent
}

resource "google_pubsub_topic_iam_member" "pubsub_dlt_publisher" {
  project = var.project_id
  topic   = google_pubsub_topic.poll_dead_letter.name
  role    = "roles/pubsub.publisher"
  member  = local.pubsub_service_agent
}

resource "google_pubsub_subscription" "poll_push" {
  name  = "cardwatch-poll-push"
  topic = google_pubsub_topic.poll_triggers.name

  ack_deadline_seconds = 600

  push_config {
    push_endpoint = "${google_cloud_run_v2_service.cardwatch_service.uri}/poll"
    oidc_token {
      service_account_email = google_service_account.pubsub_invoker.email
      audience              = google_cloud_run_v2_service.cardwatch_service.uri
    }
  }

  dead_letter_policy {
    dead_letter_topic     = google_pubsub_topic.poll_dead_letter.id
    max_delivery_attempts = 5
  }

  depends_on = [
    google_cloud_run_v2_service_iam_member.allow_pubsub_invoke,
    google_service_account_iam_member.pubsub_token_creator,
    google_pubsub_topic_iam_member.pubsub_dlt_publisher,
  ]
}

resource "google_pubsub_subscription_iam_member" "pubsub_dlt_subscriber" {
  project      = var.project_id
  subscription = google_pubsub_subscription.poll_push.name
  role         = "roles/pubsub.subscriber"
  member       = local.pubsub_service_agent
}

resource "google_cloud_scheduler_job" "category_poll_cron" {
  name        = "cardwatch-category-poll"
  description = "Publishes periodic category poll triggers to CardWatch."
  schedule    = var.poll_schedule
  region      = var.region

  pubsub_target {
    topic_name = google_pubsub_topic.poll_triggers.id
    data       = base64encode("{\"action\":\"poll_all_rules\"}")
  }
}
