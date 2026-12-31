/*
 * Harness Bench native launcher: forwards Unicode/multiline arguments verbatim
 * to the bundled Python CLI without going through cmd.exe (which truncates
 * prompts containing newlines such as Markdown image attachments).
 *
 * Build: gcc -O2 -s -o dsh.exe launcher/dsh_launcher.c
 */
#define UNICODE
#define _UNICODE
#include <windows.h>
#include <stdio.h>
#include <wchar.h>
#include <stdlib.h>

static const wchar_t* skip_program(const wchar_t* p) {
    while (*p == L' ' || *p == L'\t' || *p == L'\r' || *p == L'\n') p++;
    if (*p == L'"') {
        p++;
        while (*p && *p != L'"') p++;
        if (*p == L'"') p++;
    } else {
        while (*p && *p != L' ' && *p != L'\t' && *p != L'\r' && *p != L'\n') p++;
    }
    while (*p == L' ' || *p == L'\t') p++;
    return p;
}

int main(void) {
    wchar_t exePath[4096];
    DWORD n = GetModuleFileNameW(NULL, exePath, 4096);
    if (n == 0 || n >= 4096) {
        fprintf(stderr, "dsh launcher: cannot resolve executable path\n");
        return 111;
    }
    wchar_t* slash = wcsrchr(exePath, (wchar_t)92);
    if (slash) *slash = L'\0';

    wchar_t pyPath[4096];
    _snwprintf(pyPath, 4096, L"%ls/.venv/Scripts/python.exe", exePath);
    const wchar_t* pyExe = pyPath;
    if (GetFileAttributesW(pyPath) == INVALID_FILE_ATTRIBUTES) {
        pyExe = L"python";
    }

    wchar_t oldPp[32767];
    DWORD oldLen = GetEnvironmentVariableW(L"PYTHONPATH", oldPp, 32767);
    wchar_t newPp[32767];
    if (oldLen > 0 && oldLen < 32767) {
        _snwprintf(newPp, 32767, L"%ls;%ls", exePath, oldPp);
    } else {
        _snwprintf(newPp, 32767, L"%ls", exePath);
    }
    SetEnvironmentVariableW(L"PYTHONPATH", newPp);
    SetEnvironmentVariableW(L"PYTHONIOENCODING", L"utf-8");
    SetEnvironmentVariableW(L"PYTHONUTF8", L"1");

    const wchar_t* tail = skip_program(GetCommandLineW());
    size_t need = wcslen(pyExe) + wcslen(tail) + 64;
    wchar_t* cmd = (wchar_t*)calloc(need, sizeof(wchar_t));
    if (!cmd) return 111;
    _snwprintf(cmd, need, L"\"%ls\" -m hb_agent.cli%ls%ls",
               pyExe, *tail ? L" " : L"", tail);

    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof(si));
    si.cb = sizeof(si);
    ZeroMemory(&pi, sizeof(pi));
    BOOL ok = CreateProcessW(pyExe, cmd, NULL, NULL, TRUE, 0, NULL, NULL, &si, &pi);
    if (!ok) {
        fprintf(stderr, "dsh launcher: failed to start python (winerr=%lu)\n", GetLastError());
        free(cmd);
        return 111;
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exitCode = 111;
    GetExitCodeProcess(pi.hProcess, &exitCode);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    free(cmd);
    return (int)exitCode;
}
