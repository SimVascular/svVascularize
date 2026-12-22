# jq -nc --argjson app_id "$RELEASE_APP_ID" -f .github/rulesets/main.jq
# Each line is a disabled repository ruleset for the GitHub REST API.
def ruleset($name; $rules; $actors):
  {
    name: $name,
    target: "branch",
    enforcement: "disabled",
    conditions: {ref_name: {include: ["refs/heads/main"], exclude: []}},
    bypass_actors: $actors,
    rules: $rules
  };

15368 as $actions |
if ($app_id | type != "number" or . <= 0 or . != floor or . == $actions) then
  error("Provide the numeric ID of the dedicated release App")
else . end |
{actor_type: "Integration", actor_id: $app_id, bypass_mode: "always"} as $release |
{actor_type: "User", actor_id: 47196674, bypass_mode: "pull_request"} as $zasexton |

ruleset("Prevent deletion and force pushes to main"; [
  {type: "deletion"},
  {type: "non_fast_forward"}
]; []),

ruleset("Require smoke tests on main"; [
  {type: "required_status_checks", parameters: {
    required_status_checks: [{context: "Smoke tests", integration_id: $actions}],
    strict_required_status_checks_policy: false
  }}
]; [$release]),

ruleset("Require an approved pull request on main"; [
  {type: "pull_request", parameters: {
    required_approving_review_count: 1,
    dismiss_stale_reviews_on_push: true,
    require_code_owner_review: false,
    require_last_push_approval: false,
    required_review_thread_resolution: false
  }}
]; [$release, $zasexton])
