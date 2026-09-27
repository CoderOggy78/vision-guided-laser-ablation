#!/bin/bash
# ==============================================================================
# Helper Script to Push Vision-Guided Laser Ablation Repository to GitHub
# ==============================================================================

REPO_NAME="vision-guided-laser-ablation"

echo "=================================================================="
echo "Pushing Repository: $REPO_NAME to GitHub"
echo "=================================================================="

# Check if gh (GitHub CLI) is authenticated
if command -v gh &> /dev/null && gh auth status &> /dev/null; then
    echo "[✓] GitHub CLI is authenticated."
    echo "Creating public GitHub repository '$REPO_NAME'..."
    gh repo create "$REPO_NAME" --public --source=. --remote=origin --push
    echo "[✓] Successfully created and pushed to GitHub!"
    exit 0
fi

# Fallback: prompt for remote URL or GitHub username
if [ -n "$1" ]; then
    USERNAME="$1"
    REMOTE_URL="https://github.com/$USERNAME/$REPO_NAME.git"
    echo "Setting remote origin to: $REMOTE_URL"
    git remote remove origin 2>/dev/null || true
    git remote add origin "$REMOTE_URL"
    git branch -M main
    echo "Attempting to push to $REMOTE_URL..."
    git push -u origin main
else
    echo "To push this repository to GitHub, choose one of the following methods:"
    echo ""
    echo "Option 1 (Using GitHub CLI):"
    echo "  gh auth login"
    echo "  gh repo create $REPO_NAME --public --source=. --remote=origin --push"
    echo ""
    echo "Option 2 (Using Git Remote URL):"
    echo "  git remote add origin https://github.com/<YOUR_GITHUB_USERNAME>/$REPO_NAME.git"
    echo "  git branch -M main"
    echo "  git push -u origin main"
    echo ""
    echo "Or run this script with your GitHub username:"
    echo "  ./push_to_github.sh <YOUR_GITHUB_USERNAME>"
fi
