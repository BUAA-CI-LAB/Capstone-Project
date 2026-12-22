I'll start by exploring the workspace to understand what's available.

<tool_call>
<function=Bash>
<parameter=command>
ls -la && echo "---ASSETS---" && ls -la assets/ 2>/dev/null && echo "---VENDOR---" && ls -la vendor/ 2>/dev/null && echo "---VENDOR ADDONS---" && ls -la vendor/addons/ 2>/dev/null
</parameter>
<parameter=description>
List workspace, assets, and vendor directories
</parameter>
</function>
</tool_call>
