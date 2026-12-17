# AgentFlow one-command demo for the oral exam.
# Usage:  powershell -ExecutionPolicy Bypass -File demo.ps1
# Prints every stage of the pipeline, then the four error classes with their exit codes.

$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot

function Section($title) {
    Write-Host ""
    Write-Host ("=" * 68)
    Write-Host "  $title"
    Write-Host ("=" * 68)
}

Section "1. TEST SUITE AND STRICT TYPING"
python -m pytest -q 2>&1 | Select-Object -Last 4
python -m mypy --strict agentflow 2>&1 | Select-Object -Last 2

Section "2. LEXER  (--tokens)  examples/hello.awf"
python -m agentflow --tokens examples/hello.awf 2>&1 | Select-Object -First 9

Section "3. PARSER  (--ast)  examples/parse_ok.awf"
python -m agentflow --ast examples/parse_ok.awf 2>&1 | Select-Object -First 12

Section "4. SEMANTIC CHECK  (--check)  examples/valid_full.awf"
python -m agentflow --check examples/valid_full.awf 2>&1 | Out-String
Write-Host "exit code: $LASTEXITCODE  (0 means no diagnostics)"

Section "5. EXECUTION  (--run)  examples/run_basic.awf"
python -m agentflow --run examples/run_basic.awf 2>&1 | Out-String

Section "6. RETRY  (--run --trace)  examples/run_retry.awf"
python -m agentflow --run --trace examples/run_retry.awf 2>&1 | Out-String

Section "7. AFTER HOOKS  (--run --trace)  examples/run_after_hooks.awf"
python -m agentflow --run --trace examples/run_after_hooks.awf 2>&1 | Out-String

Section "8. DEPENDENCY GRAPH  (--graph)  examples/valid_full.awf"
python -m agentflow --graph examples/valid_full.awf 2>&1 | Out-String

Section "9. FOUR ERROR CLASSES, ONE EACH"

$cases = @(
    @{ name = "lexical  "; file = "tests\fixtures\invalid\01-lex-unexpected-char.awf" },
    @{ name = "syntax   "; file = "tests\fixtures\invalid\03-syn-missing-semicolon.awf" },
    @{ name = "semantic "; file = "tests\fixtures\invalid\13-dom-cyclic-dependency.awf" },
    @{ name = "runtime  "; file = "tests\fixtures\invalid\09-run-div-by-zero.awf" }
)

foreach ($c in $cases) {
    $out = python -m agentflow --run $c.file 2>&1 | Out-String
    $code = $LASTEXITCODE
    $m = [regex]::Match($out, "E-[A-Z]+-\d+")
    $detail = [regex]::Match($out, "Detail:.*")
    Write-Host ("{0} exit={1}  code={2}  {3}" -f $c.name, $code, $m.Value, $detail.Value)
}

Write-Host ""
Write-Host "exit code legend: 1 lexical, 2 syntax, 3 semantic, 4 runtime, 0 clean"
