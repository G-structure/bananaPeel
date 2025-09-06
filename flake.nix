{
  description = "A development environment for AI shell";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      supportedSystems = [ "x86_64-linux" "aarch64-darwin" ];

      devShellsBySystem = nixpkgs.lib.genAttrs supportedSystems (system:
        let
          pkgs = import nixpkgs {
            inherit system;
            config.allowUnfree = true;
          };

          # Helper: load .env if present
          loadDotenv = ''
            if [ -f .env ]; then
              set -a; source .env; set +a
            fi
          '';

          # Common NPM AI tools setup used in multiple shells
          npmAITools = ''
            export NPM_CONFIG_PREFIX=$PWD/.npm-global
            export PATH=$NPM_CONFIG_PREFIX/bin:$PATH
            if [ ! -x "$NPM_CONFIG_PREFIX/bin/codex" ]; then
              echo "Installing OpenAI Codex CLI..."
              npm install -g @openai/codex
            fi
            if [ ! -x "$NPM_CONFIG_PREFIX/bin/claude" ]; then
              echo "Installing Anthropic Claude CLI..."
              npm install -g @anthropic-ai/claude-code
            fi
            if [ ! -x "$NPM_CONFIG_PREFIX/bin/gemini" ]; then
              echo "Installing Google Gemini CLI..."
              npm install --engine-strict -g @google/gemini-cli@latest
            fi
          '';

        in
        {
          default = pkgs.mkShell {
            packages = [
              pkgs.nodejs_20
              pkgs.nodePackages.npm
            ];
            shellHook = ''
              ${loadDotenv}
              ${npmAITools}
            '';
          };
        }
      );
    in
    {
      devShells = devShellsBySystem;
    };
}
