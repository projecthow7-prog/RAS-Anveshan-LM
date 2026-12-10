#!/usr/bin/env bash
# agent_runner.sh — Autonomous Execution & Anti-Hallucination Reporter (Termux / Linux)
set -u

PROJECT_DIR="${PWD}"
LOG_DIR="${PROJECT_DIR}/.agent_logs"
FEEDBACK_FILE="${LOG_DIR}/last_feedback.txt"
CMD_FILE="${LOG_DIR}/last_command.sh"
mkdir -p "${LOG_DIR}"

echo "========================================================"
echo " Agentic Runner Active in: ${PROJECT_DIR}"
echo " Paste AI bash script below, then type 'RUN' on a new line."
echo " Type 'EXIT' to quit."
echo "========================================================"

while true; do
    echo ""
    echo ">>> Waiting for AI script (end with 'RUN' on its own line):"
    : > "${CMD_FILE}"
    FIRST_LINE=1

    while IFS= read -r line; do
        if [[ "${FIRST_LINE}" -eq 1 && "${line}" == "EXIT" ]]; then
            echo "Exiting Agentic Runner."
            exit 0
        fi
        FIRST_LINE=0
        if [[ "${line}" == "RUN" ]]; then
            break
        fi
        printf '%s\n' "${line}" >> "${CMD_FILE}"
    done

    # Workspace Safety Guard: block catastrophic outside-project commands
    if grep -Eq '(rm[[:space:]]+-rf[[:space:]]+(/|~|\$HOME|\.\.)|mkfs\.|dd[[:space:]]+if=|:\(\)\{)' "${CMD_FILE}"; then
        echo "[BLOCKED] Dangerous system-wide command detected. Refused to run."
        cat <<EOF > "${FEEDBACK_FILE}"
[RUNNER_STATUS]: BLOCKED_DANGEROUS_COMMAND
Reason: Command attempted destructive operation outside workspace (${PROJECT_DIR}).
Rewrite the command strictly inside the current project directory.
EOF
        cat "${FEEDBACK_FILE}"
        continue
    fi

    echo ">>> Executing inside ${PROJECT_DIR}..."
    START_TS=$(date +%s)

    # Execute AI script and capture combined stdout + stderr
    OUTPUT_LOG="${LOG_DIR}/raw_output.log"
    (
        cd "${PROJECT_DIR}" || exit 1
        bash "${CMD_FILE}"
    ) > "${OUTPUT_LOG}" 2>&1
    EXIT_CODE=$?

    END_TS=$(date +%s)
    DURATION=$((END_TS - START_TS))

    # Build Anti-Hallucination Ground-Truth Report
    {
        echo "=== AGENT EXECUTION REPORT ==="
        echo "EXIT_CODE: ${EXIT_CODE}"
        echo "DURATION_SEC: ${DURATION}"
        echo "WORKING_DIR: ${PROJECT_DIR}"
        echo ""
        echo "--- COMMAND OUTPUT (STDOUT + STDERR) ---"
        tail -n 200 "${OUTPUT_LOG}"
        echo ""
        echo "--- WORKSPACE FILE TREE ---"
        find . -maxdepth 4 \
            -not -path '*/.*' \
            -not -path './__pycache__*' \
            -not -path './.venv*' \
            -not -path './node_modules*' \
            | sort
        echo ""
        echo "--- EMPTY / ZERO-BYTE FILES ---"
        EMPTY_FILES=$(find . -type f -empty -not -path '*/.*' -not -path './.venv*')
        if [[ -z "${EMPTY_FILES}" ]]; then
            echo "NONE"
        else
            echo "${EMPTY_FILES}"
        fi
        echo ""
        echo "--- STUB / UNIMPLEMENTED MARKERS (TODO / NotImplementedError) ---"
        STUBS=$(grep -rnE '(TODO|FIXME|NotImplementedError|pass[[:space:]]*#[[:space:]]*stub)' \
            --exclude-dir='.git' --exclude-dir='.agent_logs' --exclude-dir='.venv' --exclude-dir='__pycache__' \
            --exclude='agent_runner.sh' . 2>/dev/null | head -n 40)
        if [[ -z "${STUBS}" ]]; then
            echo "NONE"
        else
            echo "${STUBS}"
        fi
        echo "=== END REPORT ==="
    } > "${FEEDBACK_FILE}"

    echo ""
    cat "${FEEDBACK_FILE}"

    # Auto-copy to clipboard on Termux if termux-api is installed
    if command -v termux-clipboard-set >/dev/null 2>&1; then
        termux-clipboard-set < "${FEEDBACK_FILE}"
        echo "[Termux] Report auto-copied to clipboard. Paste directly to AI."
    else
        echo "[Saved] Copy report from: ${FEEDBACK_FILE}"
    fi
done

