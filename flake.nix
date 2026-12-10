{
  description = "GCNN research: reproducible XeLaTeX build and watch commands";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = {
    nixpkgs,
    flake-utils,
    ...
  }:
    flake-utils.lib.eachDefaultSystem (
      system: let
        pkgs = nixpkgs.legacyPackages.${system};

        # Packages used by the article and presentation sources.
        # chktex is included so texlab can report style diagnostics.
        tex = pkgs.texliveSmall.withPackages (ps:
          with ps; [
            latexmk
            chktex
            beamer
            fontspec
            polyglossia
            hyphen-russian
            newcomputermodern
            extsizes
            amsmath
            amsfonts
            pgf
            enumitem
            hyperref
            helvetic
            titlesec
            fancyhdr
          ]);

        usage = command: ''
          echo "Usage: ${command} <file.tex>" >&2
          echo "Available TeX files:" >&2
          for candidate in ./*.tex; do
            if [ -f "$candidate" ]; then
              echo "  ''${candidate#./}" >&2
            fi
          done
          exit 2
        '';

        # latexmk -pvc: rebuild on every save, keep zathura open on the result.
        # zathura watches the PDF inode and reloads itself, so nvim in one window
        # and this in another is all the loop needs.
        watch = pkgs.writeShellScriptBin "tex-watch" ''
          set -eu
          if [ "$#" -ne 1 ]; then
            ${usage "tex-watch"}
          fi
          file="$1"
          if [ ! -f "$file" ]; then
            echo "TeX file not found: $file" >&2
            exit 1
          fi
          exec ${pkgs.lib.getExe' tex "latexmk"} \
            -pdfxe -synctex=1 -interaction=nonstopmode -file-line-error \
            -outdir=build -pvc \
            -e '$pdf_previewer = q[${pkgs.lib.getExe pkgs.zathura} %O %S]' \
            "$file"
        '';

        build = pkgs.writeShellScriptBin "tex-build" ''
          set -eu
          if [ "$#" -ne 1 ]; then
            ${usage "tex-build"}
          fi
          file="$1"
          if [ ! -f "$file" ]; then
            echo "TeX file not found: $file" >&2
            exit 1
          fi
          exec ${pkgs.lib.getExe' tex "latexmk"} \
            -pdfxe -synctex=1 -interaction=nonstopmode -file-line-error \
            -outdir=build "$file"
        '';
      in {
        devShells.default = pkgs.mkShell {
          packages = [tex pkgs.texlab pkgs.tex-fmt pkgs.zathura build watch];
        };
      }
    );
}
