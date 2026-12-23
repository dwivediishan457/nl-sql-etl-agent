import os
import re
import json
import uuid
import urllib.parse
from typing import Annotated, Literal
from typing_extensions import TypedDict

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, inspect, text
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, AnyMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

# ---------------------------------------------------------
# 1. CONNECT TO LOCAL MACOS MYSQL SERVER
# ---------------------------------------------------------
USER = os.getenv("MYSQL_USER", "root")
RAW_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
ENCODED_PASSWORD = urllib.parse.quote_plus(RAW_PASSWORD)
HOST = os.getenv("MYSQL_HOST", "127.0.0.1")
PORT = os.getenv("MYSQL_PORT", "3306")
DB_NAME = os.getenv("MYSQL_DB", "autonomous_erp")

SERVER_URI = f"mysql+pymysql://{USER}:{ENCODED_PASSWORD}@{HOST}:{PORT}"
DB_URI = f"{SERVER_URI}/{DB_NAME}"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SUPPORTED_EXTS = (".csv", ".xlsx", ".xls")


def get_engine():
    server_engine = create_engine(SERVER_URI)
    with server_engine.begin() as conn:
        conn.execute(text(f"CREATE DATABASE IF NOT EXISTS `{DB_NAME}`;"))
    return create_engine(DB_URI, pool_pre_ping=True)


engine = get_engine()


def sanitize_name(name: str) -> str:
    """Converts messy Excel/CSV sheet and column names into clean MySQL identifiers."""
    clean = re.sub(r"[^a-zA-Z0-9_]", "_", str(name).strip().lower())
    clean = re.sub(r"_+", "_", clean).strip("_")
    if not clean or clean[0].isdigit():
        clean = f"col_{clean}"
    return clean[:60]


def normalize_token(text_val: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text_val.lower())


def resolve_file_path(file_query: str) -> str:
    """Finds a CSV/Excel file by exact path, filename, or fuzzy partial name."""
    cleaned = file_query.strip().strip("'\"")
    if os.path.exists(cleaned):
        return cleaned

    local_candidate = os.path.join(BASE_DIR, cleaned)
    if os.path.exists(local_candidate):
        return local_candidate

    query_norm = normalize_token(os.path.splitext(cleaned)[0])
    if not query_norm:
        return ""

    data_files = [f for f in os.listdir(BASE_DIR) if f.lower().endswith(SUPPORTED_EXTS)]
    for fname in data_files:
        stem_norm = normalize_token(os.path.splitext(fname)[0])
        if query_norm == stem_norm or query_norm in stem_norm or stem_norm in query_norm:
            return os.path.join(BASE_DIR, fname)

    return ""


def push_file_to_mysql(file_source: str, table_name: str = "", mode: str = "replace") -> str:
    """Loads a CSV, XLSX, or XLS file (all sheets) directly into MySQL."""
    ext = os.path.splitext(file_source)[1].lower()
    base_table = sanitize_name(table_name or os.path.splitext(os.path.basename(file_source))[0])
    loaded_summary = []

    if ext == ".csv":
        df = pd.read_csv(file_source)
        df.columns = [sanitize_name(c) for c in df.columns]
        df.to_sql(base_table, con=engine, if_exists=mode, index=False)
        loaded_summary.append(f"`{base_table}` ({len(df)} rows, {len(df.columns)} columns)")

    elif ext in (".xlsx", ".xls"):
        sheets = pd.read_excel(file_source, sheet_name=None)
        for sheet_name, df in sheets.items():
            if df.empty:
                continue
            target_table = base_table if len(sheets) == 1 else f"{base_table}_{sanitize_name(sheet_name)}"
            df.columns = [sanitize_name(c) for c in df.columns]
            df.to_sql(target_table, con=engine, if_exists=mode, index=False)
            loaded_summary.append(f"`{target_table}` ({len(df)} rows, {len(df.columns)} columns)")
    else:
        return f"Unsupported file format: {ext}. Use .csv, .xlsx, or .xls."

    if not loaded_summary:
        return "The file was empty—no tables created."

    return f"Loaded `{os.path.basename(file_source)}` into MySQL -> " + " | ".join(loaded_summary)


# ---------------------------------------------------------
# 2. AUTONOMOUS MYSQL TOOLS
# ---------------------------------------------------------
@tool
def list_available_files() -> str:
    """List all .csv, .xlsx, and .xls files currently in the project folder."""
    files = [f for f in os.listdir(BASE_DIR) if f.lower().endswith(SUPPORTED_EXTS)]
    if not files:
        return "No CSV or Excel files found in the project folder."
    return f"Available files in folder: {', '.join(files)}"


@tool
def inspect_mysql_tables() -> str:
    """List all tables in MySQL along with exact column names, data types, row counts, and 3 sample rows."""
    inspector = inspect(engine)
    tables = inspector.get_table_names()
    if not tables:
        return f"Database `{DB_NAME}` is currently empty. Load a CSV or Excel file first."

    details = []
    with engine.connect() as conn:
        for table in tables:
            cols = inspector.get_columns(table)
            col_list = ", ".join([f"{c['name']} ({c['type']})" for c in cols])
            row_count = conn.execute(text(f"SELECT COUNT(*) FROM `{table}`")).scalar()
            sample = conn.execute(text(f"SELECT * FROM `{table}` LIMIT 3")).fetchall()
            details.append(f"TABLE: `{table}` (Total rows: {row_count})\nColumns: {col_list}\nSample: {sample}")
    return "\n\n".join(details)


@tool
def load_local_excel_or_csv(file_name_or_path: str, table_name: str = "", mode: str = "replace") -> str:
    """Load an Excel (.xlsx/.xls) or CSV (.csv) file into MySQL using its name or path."""
    resolved = resolve_file_path(file_name_or_path)
    if not resolved:
        available = [f for f in os.listdir(BASE_DIR) if f.lower().endswith(SUPPORTED_EXTS)]
        return f"Could not find a file matching '{file_name_or_path}'. Files currently in folder: {available}"
    try:
        return push_file_to_mysql(resolved, table_name=table_name, mode=mode)
    except Exception as e:
        return f"File Load Error: {str(e)}"


@tool
def query_mysql(sql_query: str) -> str:
    """Run a SELECT, SHOW, or DESCRIBE query on MySQL and return the output table."""
    try:
        with engine.connect() as conn:
            df = pd.read_sql_query(text(sql_query), conn)
        if df.empty:
            return "Query executed: 0 rows returned."
        return df.head(50).to_markdown(index=False)
    except Exception as e:
        return f"MySQL Query Error: {str(e)}. Check column names with inspect_mysql_tables and retry."


@tool
def edit_mysql_database(sql_statements: str) -> str:
    """
    Autonomously execute one or more MySQL write/DDL statements (UPDATE, INSERT, DELETE, ALTER TABLE,
    CREATE TABLE, DROP TABLE) separated by semicolons to edit, clean, or restructure MySQL data.
    """
    statements = [s.strip() for s in sql_statements.split(";") if s.strip()]
    if not statements:
        return "No SQL statements provided."

    total_affected = 0
    try:
        with engine.begin() as conn:
            for stmt in statements:
                res = conn.execute(text(stmt))
                if res.rowcount and res.rowcount > 0:
                    total_affected += res.rowcount
        return f"Executed {len(statements)} SQL statement(s) on MySQL successfully. Rows affected: {total_affected}."
    except Exception as e:
        return f"MySQL Edit Error: {str(e)}. Inspect schema and fix the SQL statement."


@tool
def retrieve_mysql_to_file(sql_query: str, output_filename: str = "retrieved_mysql_data.xlsx") -> str:
    """Retrieve data from MySQL via a SELECT query and save it as an .xlsx or .csv file in the project folder."""
    try:
        with engine.connect() as conn:
            df = pd.read_sql_query(text(sql_query), conn)
        ext = os.path.splitext(output_filename)[1].lower()
        if ext not in (".xlsx", ".csv"):
            output_filename += ".xlsx"
            ext = ".xlsx"

        out_path = os.path.join(BASE_DIR, output_filename)
        if ext == ".csv":
            df.to_csv(out_path, index=False)
        else:
            df.to_excel(out_path, index=False)

        return f"Retrieved {len(df)} rows from MySQL and saved to `{output_filename}`."
    except Exception as e:
        return f"Retrieve/Export Error: {str(e)}"


TOOLS = [
    list_available_files,
    inspect_mysql_tables,
    load_local_excel_or_csv,
    query_mysql,
    edit_mysql_database,
    retrieve_mysql_to_file,
]
VALID_TOOL_NAMES = {t.name for t in TOOLS}

# ---------------------------------------------------------
# 3. AUTONOMOUS LANGGRAPH AGENT
# ---------------------------------------------------------
# Tip: Switch to "llama3.1:8b" if you want stronger multi-step tool calling
llm = ChatOllama(model="qwen2.5-coder:7b", temperature=0).bind_tools(TOOLS)

SYSTEM_PROMPT = f"""You are an Autonomous MySQL Database Execution Agent connected directly to `{DB_NAME}` on macOS.
You have direct programmatic access to MySQL and local CSV/Excel files via your tools. NEVER tell the user to run SQL manually—always execute the tools yourself.

Strict Rules:
1. NEVER end a response with generic filler questions like "Would you like to inspect the tables or perform any other operations?".
2. When asked to load or import a dataset, immediately call `load_local_excel_or_csv`.
3. Before writing SELECT, EDIT, or RETRIEVE SQL, call `inspect_mysql_tables` ONCE if you haven't already seen the schema in this chat—never inspect the same table repeatedly in one turn.
4. If the user asks to add a new category or record to an existing table without specifying which existing rows to UPDATE or the column values for a new INSERT row, ask ONE concise, specific question listing the missing values needed to run the SQL.
5. Whenever you execute `edit_mysql_database`, immediately call `query_mysql` to verify the updated rows and then report the final result concisely."""


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def parse_text_tool_calls(text_content: str) -> list[dict]:
    calls = []
    decoder = json.JSONDecoder()
    idx = 0
    while idx < len(text_content):
        brace_pos = text_content.find("{", idx)
        if brace_pos == -1:
            break
        try:
            obj, end_idx = decoder.raw_decode(text_content, brace_pos)
            if isinstance(obj, dict) and obj.get("name") in VALID_TOOL_NAMES:
                calls.append({
                    "name": obj["name"],
                    "args": obj.get("arguments", obj.get("args", {})),
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                    "type": "tool_call",
                })
                idx = end_idx
            else:
                idx = brace_pos + 1
        except json.JSONDecodeError:
            idx = brace_pos + 1
    return calls


def agent_node(state: AgentState):
    base_messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm.invoke(base_messages)

    if not getattr(response, "tool_calls", None) and response.content:
        parsed_calls = parse_text_tool_calls(response.content)
        if parsed_calls:
            return {"messages": [AIMessage(content="", tool_calls=parsed_calls)]}

    if not getattr(response, "tool_calls", None) and isinstance(state["messages"][-1], HumanMessage):
        nudge = SystemMessage(
            content="STOP. Do NOT reply with filler text. Either call the required tool right now, or if row/column values are missing to write valid SQL, ask ONE specific question for those values."
        )
        retry_response = llm.invoke(base_messages + [response, nudge])
        if not getattr(retry_response, "tool_calls", None) and retry_response.content:
            parsed_calls = parse_text_tool_calls(retry_response.content)
            if parsed_calls:
                return {"messages": [AIMessage(content="", tool_calls=parsed_calls)]}
        return {"messages": [retry_response]}

    return {"messages": [response]}


def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
    last_msg = state["messages"][-1]
    if getattr(last_msg, "tool_calls", None):
        return "tools"
    return END


builder = StateGraph(AgentState)
builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(TOOLS))
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", should_continue)
builder.add_edge("tools", "agent")

mysql_agent = builder.compile(checkpointer=MemorySaver())

# ---------------------------------------------------------
# 4. INTERACTIVE STREAMING TERMINAL LOOP
# ---------------------------------------------------------
if __name__ == "__main__":
    local_files = [f for f in os.listdir(BASE_DIR) if f.lower().endswith(SUPPORTED_EXTS)]
    print(f"\nConnected to MySQL `{DB_NAME}` at {HOST}:{PORT}!")
    if local_files:
        print(f"Detected data files in folder: {', '.join(local_files)}")
    print("Type commands in plain English (or 'exit' to quit).\n")

    config = {
        "configurable": {"thread_id": "mysql-terminal-session"},
        "recursion_limit": 12,
    }

    while True:
        user_input = input("You > ").strip()
        if user_input.lower() in ("exit", "quit"):
            break
        if not user_input:
            continue

        print("Agent > Thinking...", flush=True)
        final_reply = ""

        try:
            for event in mysql_agent.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=config,
                stream_mode="updates",
            ):
                for node_name, node_output in event.items():
                    last_msg = node_output["messages"][-1]
                    if node_name == "agent" and getattr(last_msg, "tool_calls", None):
                        tool_names = [tc["name"] for tc in last_msg.tool_calls]
                        print(f"  [Calling tool: {', '.join(tool_names)}]", flush=True)
                    elif node_name == "tools":
                        print("  [Tool finished]", flush=True)
                    elif node_name == "agent" and last_msg.content:
                        final_reply = last_msg.content
        except Exception as e:
            final_reply = f"Execution stopped: {str(e)}"

        print(f"\nAgent > {final_reply}\n")
