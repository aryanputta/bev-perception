# stop_all.ps1 — Kill all DriveVLM-mini Python processes and free GPU memory
# Run from anywhere: powershell -ExecutionPolicy Bypass -File stop_all.ps1
# Or in terminal: .\stop_all.ps1

Write-Host "Stopping all bev-perception Python processes..." -ForegroundColor Yellow

$procs = Get-Process python -ErrorAction SilentlyContinue |
         Where-Object { $_.CommandLine -like "*bev-perception*" -or $_.CommandLine -like "*live_demo*" -or $_.CommandLine -like "*train*" -or $_.CommandLine -like "*eval*" }

if ($procs) {
    foreach ($p in $procs) {
        Write-Host "  Stopping PID $($p.Id): $($p.CommandLine.Substring(0, [Math]::Min(80,$p.CommandLine.Length)))"
        Stop-Process -Id $p.Id -Force
    }
    Write-Host "Done. $($procs.Count) process(es) stopped." -ForegroundColor Green
} else {
    # Fallback: stop any Python process using significant memory (>200MB)
    $heavy = Get-Process python -ErrorAction SilentlyContinue |
             Where-Object { $_.WorkingSet -gt 200MB }
    if ($heavy) {
        Write-Host "No bev-perception processes found by name, but found $($heavy.Count) heavy Python process(es):"
        $heavy | ForEach-Object { Write-Host "  PID $($_.Id)  RAM $([math]::Round($_.WorkingSet/1MB))MB" }
        $ans = Read-Host "Stop all of them? (y/N)"
        if ($ans -eq 'y') {
            $heavy | Stop-Process -Force
            Write-Host "Stopped." -ForegroundColor Green
        }
    } else {
        Write-Host "No active bev-perception processes found." -ForegroundColor Cyan
    }
}

# Report GPU state
Write-Host ""
Write-Host "GPU memory after cleanup:" -ForegroundColor Cyan
$python = (Get-Command python -ErrorAction SilentlyContinue)?.Source
if (-not $python) { $python = "python" }
& $python -c "
import torch
if torch.cuda.is_available():
    a = torch.cuda.memory_allocated()/1e9
    r = torch.cuda.memory_reserved()/1e9
    t = torch.cuda.get_device_properties(0).total_memory/1e9
    print(f'  Allocated: {a:.2f} GB  Reserved: {r:.2f} GB  Total: {t:.1f} GB')
    torch.cuda.empty_cache()
    print('  Cache cleared.')
else:
    print('  No GPU detected.')
" 2>$null

Write-Host ""
Write-Host "All clear. Your PC is free." -ForegroundColor Green
