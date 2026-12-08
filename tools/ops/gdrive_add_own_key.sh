#!/usr/bin/env bash
set -uo pipefail
NAME=${1:-gdriveown}
RE_ID='^[0-9]{6,}-[A-Za-z0-9_]+\.apps\.googleusercontent\.com$'
RE_SEC_NEW='^GOCSPX-[A-Za-z0-9_-]{20,}$'
SHARED_PROJECT=202264815644

die() { echo "ERROR: $*" >&2; exit 1; }

validate() {
  local cid=$1 csec=$2
  if [[ "${cid}" == AIza* || "${csec}" == AIza* ]]; then
    echo "REFUSED: that is a Google API key (AIza...). rclone cannot upload into a private Drive with an API key - Google only lets API keys read public data." >&2
    echo "         You need an OAuth client of type 'Desktop app': a Client ID ending .apps.googleusercontent.com and a Client secret starting GOCSPX-." >&2
    return 1
  fi
  [[ "${cid}" =~ ${RE_ID} ]] || { echo "REFUSED: the Client ID should look like 123456789012-abcdef.apps.googleusercontent.com" >&2; return 1; }
  if [[ "${cid%%-*}" == "${SHARED_PROJECT}" ]]; then
    echo "REFUSED: that Client ID belongs to rclone's shared project ${SHARED_PROJECT} - it is the one we are trying to get away from." >&2
    return 1
  fi
  [[ "${csec}" =~ ${RE_SEC_NEW} ]] || echo "NOTE: the secret does not start with GOCSPX- (older clients have another shape); going on." >&2
  echo "OK: Client ID is in Google project ${cid%%-*} (not the shared ${SHARED_PROJECT})."
  return 0
}

if [[ "${GDRIVE_OWN_DRYRUN:-0}" == 1 ]]; then
  validate "${CID:-}" "${CSEC:-}"
  exit $?
fi

command -v rclone > /dev/null || die "rclone is not installed"
if rclone listremotes | grep -qx "${NAME}:"; then die "an rclone connection called ${NAME}: already exists (remove it first with: rclone config delete ${NAME})"; fi

read -r -p "Client ID (ends .apps.googleusercontent.com): " CID
read -r -s -p "Client secret (starts GOCSPX-, hidden): " CSEC; echo
validate "${CID}" "${CSEC}" || exit 2

echo "Starting the sign-in; a browser window opens.  Choose the Google account that owns the Drive, press Continue on the 'Google hasn't verified this app' page, then Allow."
rclone config create "${NAME}" drive client_id "${CID}" client_secret "${CSEC}" scope drive || die "rclone could not create the connection"
unset CSEC

echo "--- check (counts only) ---"
rclone about "${NAME}:" || die "the new connection cannot reach the Drive"
n=$(rclone lsf "${NAME}:starlight quants" --max-depth 1 2> /dev/null | wc -l)
echo "folder 'starlight quants' on ${NAME}: ${n} entries"
[[ "${n}" -gt 0 ]] || die "the new connection sees no 'starlight quants' folder: signed in with a different Google account?"
echo "DONE: ${NAME}: works with your own Google project ${CID%%-*}.  Tell the agent 'own key ready, connection ${NAME}'."
