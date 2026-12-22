output "service_url" {
  description = "Deployed Cloud Run service URL."
  value       = google_cloud_run_v2_service.cardwatch_service.uri
}

output "runtime_service_account" {
  description = "Least-privilege runtime Service Account email."
  value       = google_service_account.cardwatch_runner.email
}

output "poll_topic_name" {
  description = "Pub/Sub topic triggering scheduled category polls."
  value       = google_pubsub_topic.poll_triggers.name
}

output "state_db_connection_name" {
  description = "Cloud SQL connection name for persistent sessions and anti-spam dedup."
  value       = google_sql_database_instance.cardwatch_state.connection_name
}

output "resume_token_secret_id" {
  description = "Secret Manager ID holding the generated X-Resume-Token value required by POST /resume."
  value       = google_secret_manager_secret.resume_token.secret_id
}
