import streamlit as st
import pandas as pd
from langchain_groq.chat_models import ChatGroq
import os
from pandasai import SmartDataframe
from pandasai.exceptions import NoCodeFoundError
import sqlite3

# Streamlit page configuration
st.set_page_config(
    page_title="PULSE | AI Data Workspace",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

def init_llm():
    """Initialize the Groq LLM."""
    try:
        return ChatGroq(model_name="qwen/qwen3.8-27b", api_key=os.environ["GROQ_API_KEY"])
    except KeyError:
        st.error("Error: GROQ_API_KEY environment variable not set.")
        return None
    except Exception as e:
        st.error(f"Error initializing LLM: {e}")
        return None

def improve_prompt(llm, original_prompt, columns):
    """Refine the prompt for better visualization or clarity using dataset columns."""
    columns_str = ", ".join(columns)
    meta_prompt = f"""
    You are an expert data analyst using PandasAI to analyze a dataset with columns: {columns_str}.
    The user's query is: '{original_prompt}'.
    Rewrite the query to meet these criteria:
    1. Be concise, specific, and optimized for PandasAI data analysis or visualization (e.g., bar chart, line plot, scatter plot, table).
    2. Explicitly reference one or more relevant columns from the dataset to address the query.
    3. Specify a clear, actionable output, such as a visualization (e.g., 'plot a bar chart') or aggregation (e.g., 'calculate the average').
    4. Replace vague terms (e.g., 'show trends') with precise instructions (e.g., 'plot a line chart of [column] over [time_column]').
    5. Choose a visualization type that suits the query and data context (e.g., line chart for time series, bar chart for comparisons, scatter plot for relationships).
    6. Ensure the query is executable by PandasAI and avoids overly complex or ambiguous phrasing.
    Example:
    - Original: "Show population trends"
    - Rewritten: "Plot a line chart of population by year for each country"
    Return only the rewritten query as a single sentence.
    """
    try:
        return llm.invoke(meta_prompt).content.strip()
    except Exception as e:
        st.warning(f"Prompt improvement failed: {e}")
        return original_prompt

def chatbot_fallback(llm, question, columns):
    """Provide a fallback chatbot response using dataset columns."""
    columns_str = ", ".join(columns)
    fallback_prompt = f"""
    You are a data analysis assistant using PandasAI with a dataset containing columns: {columns_str}.
    The user's query is: '{question}'.
    Provide a concise response (2-3 sentences) that:
    1. Addresses the query using general data analysis principles if specific data is inaccessible.
    2. Suggests 1-2 relevant columns from the dataset to analyze the query effectively.
    3. Recommends a specific, PandasAI-compatible analysis or visualization (e.g., bar chart, line plot, summary table).
    4. If the query is vague, briefly explain why and suggest a precise, actionable query using the available columns.
    Example:
    - Query: "What about population?"
    - Response: "The query is vague. To analyze population, plot a bar chart of population by country or calculate the average population by year. Relevant columns: country, population, year."
    Ensure the response is clear, actionable, and tailored to PandasAI's capabilities (e.g., simple visualizations, aggregations).
    """
    try:
        response = llm.invoke(fallback_prompt).content.strip()
        # Validate that the response references at least one column
        if not any(col in response for col in columns):
            return f"The query '{question}' is unclear. Try plotting a bar chart of {columns[0]} by {columns[1] if len(columns) > 1 else columns[0]}. Relevant columns: {columns_str}."
        return response
    except Exception as e:
        return f"Fallback response error: {e}"

def llm_direct_chat(llm, question):
    """Directly chat with the LLM for a general response."""
    try:
        prompt = f"""
        You are a helpful assistant. The user asked: '{question}'.
        Provide a clear, concise, and informative response based on general knowledge.
        If the question is about data analysis, suggest a general approach without assuming access to a specific dataset.
        """
        return llm.invoke(prompt).content.strip()
    except Exception as e:
        return f"Error in direct LLM response: {e}"

def is_visualization(answer):
    """Check if the response contains a visualization."""
    if not isinstance(answer, str) and answer is not None:
        return True
    if isinstance(answer, str):
        keywords = ["chart", "plot", "graph", "figure", "visualization"]
        return any(keyword in answer.lower() for keyword in keywords)
    return False

def is_meaningful_text(answer):
    """Check if the response contains meaningful text output, excluding PandasAI error messages."""
    if not isinstance(answer, str) or not answer.strip():
        return False
    error_indicators = [
        "unfortunately, i was not able to answer your question",
        "no code found in the response",
        "error"
    ]
    return not any(indicator in answer.lower() for indicator in error_indicators)

def load_data(uploaded_file, file_type, table_name=None):
    """Load data from uploaded file based on file type."""
    try:
        if file_type == "csv":
            return pd.read_csv(uploaded_file)
        elif file_type == "xlsx":
            return pd.read_excel(uploaded_file)
        elif file_type == "db":
            if not table_name:
                raise ValueError("Table name is required for SQLite database files.")
            conn = sqlite3.connect(uploaded_file)
            df = pd.read_sql(f"SELECT * FROM {table_name}", conn)
            conn.close()
            return df
        else:
            raise ValueError("Unsupported file type.")
    except Exception as e:
        st.error(f"Error loading file: {e}")
        return None

def apply_styles():
    """Apply the dashboard's visual theme."""
    st.markdown(
        """
        <style>
        :root {
            --ink: #000000;
            --muted: #000000;
            --line: #e2e8d8;
            --surface: #ffffff;
            --canvas: #f7f8f3;
            --accent: #b7e45b;
            --accent-dark: #a7d34d;
        }

        html, body, [class*="css"] {
            font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }
        *, *::before, *::after {
            color: #000000 !important;
        }
        ::placeholder {
            color: #000000 !important;
            opacity: 1;
        }
        [data-testid="stCaptionContainer"] {
            opacity: 1 !important;
        }
        [data-testid="stDataFrame"] {
            --gdg-text-dark: #000000;
            --gdg-text-medium: #000000;
            --gdg-text-light: #000000;
        }
        [data-testid="stAppViewContainer"] {
            background: var(--canvas);
        }
        [data-testid="stHeader"] {
            background: transparent;
        }
        [data-testid="stMainBlockContainer"] {
            max-width: 1360px;
            padding-top: 1.6rem;
            padding-bottom: 3.5rem;
        }
        [data-testid="stSidebar"] {
            background: var(--surface);
            border-right: 1px solid var(--line);
        }
        [data-testid="stSidebar"] > div:first-child {
            padding-top: 1.5rem;
        }
        [data-testid="stSidebar"] [data-testid="stFileUploader"] {
            border: 1px dashed #cbd5e1;
            border-radius: 16px;
            background: #fbfcf8;
        }
        [data-testid="stSidebar"] [data-testid="stFileUploader"]:hover {
            border-color: var(--accent);
        }
        [data-testid="stMetric"] {
            padding: 1.15rem 1.25rem;
            border: 1px solid var(--line);
            border-radius: 18px;
            background: var(--surface);
            box-shadow: 0 8px 24px rgba(30, 45, 16, 0.035);
        }
        [data-testid="stMetricLabel"] p {
            color: var(--muted);
            font-size: 0.78rem;
            font-weight: 600;
        }
        [data-testid="stMetricValue"] {
            color: var(--ink);
            font-size: 1.55rem;
            font-weight: 700;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            border-color: var(--line);
            border-radius: 20px;
            background: var(--surface);
            box-shadow: 0 10px 28px rgba(30, 45, 16, 0.035);
        }
        [data-testid="stDataFrame"] {
            border: 1px solid var(--line);
            border-radius: 10px;
            overflow: hidden;
        }
        .brand {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            margin: 0.15rem 0 2.3rem;
        }
        .brand-mark {
            display: grid;
            width: 42px;
            height: 42px;
            place-items: center;
            border-radius: 15px;
            background: var(--accent);
            font-size: 1.2rem;
            font-weight: 800;
        }
        .brand-name {
            color: var(--ink);
            font-size: 1rem;
            font-weight: 800;
            letter-spacing: 0.1em;
        }
        .brand-caption {
            margin-top: 0.15rem;
            color: var(--muted);
            font-size: 0.74rem;
        }
        .sidebar-label, .eyebrow {
            color: #000000;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.14em;
            text-transform: uppercase;
        }
        .hero-shell {
            position: relative;
            min-height: 270px;
            overflow: hidden;
            margin-bottom: 1.75rem;
            padding: 2.25rem 2.5rem;
            border: 1px solid #e0e7d5;
            border-radius: 26px;
            background:
                radial-gradient(circle at 85% 22%, rgba(183, 228, 91, 0.2), transparent 28%),
                linear-gradient(115deg, #ffffff 0%, #fbfcf6 60%, #f1f7e6 100%);
        }
        .hero-content {
            position: relative;
            z-index: 1;
            max-width: 720px;
        }
        .hero-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 1.15rem;
            padding: 0.4rem 0.72rem;
            border: 1px solid #dce8c8;
            border-radius: 999px;
            background: #f2f8e6;
            font-size: 0.72rem;
            font-weight: 750;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }
        .hero-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #91c83e;
        }
        .page-heading {
            margin: 0 0 0.75rem;
            color: var(--ink);
            font-size: clamp(2.4rem, 4vw, 3.45rem);
            font-weight: 800;
            letter-spacing: -0.055em;
            line-height: 1.02;
        }
        .page-description {
            max-width: 720px;
            margin-bottom: 1.1rem;
            color: var(--muted);
            font-size: 1.02rem;
            line-height: 1.65;
        }
        .hero-meta {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.7rem;
            font-size: 0.78rem;
            font-weight: 650;
        }
        .hero-meta-separator {
            width: 4px;
            height: 4px;
            border-radius: 50%;
            background: #97a184;
        }
        .hero-art {
            position: absolute;
            top: 50%;
            right: 7%;
            width: 210px;
            height: 210px;
            transform: translateY(-50%);
            border: 1px solid rgba(95, 121, 57, 0.16);
            border-radius: 50%;
            background: rgba(255, 255, 255, 0.24);
        }
        .hero-art::before,
        .hero-art::after {
            position: absolute;
            inset: 20px;
            border: 1px solid rgba(95, 121, 57, 0.18);
            border-radius: 50%;
            content: "";
        }
        .hero-art::after {
            inset: 42px;
        }
        .hero-art-mark {
            position: absolute;
            top: 50%;
            left: 50%;
            display: grid;
            width: 76px;
            height: 76px;
            place-items: center;
            transform: translate(-50%, -50%) rotate(-8deg);
            border: 1px solid rgba(0, 0, 0, 0.08);
            border-radius: 24px;
            background: var(--accent);
            box-shadow: 0 14px 30px rgba(56, 76, 24, 0.14);
            font-size: 1.8rem;
            font-weight: 800;
        }
        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.35rem 0.7rem;
            border: 1px solid #dce8c8;
            border-radius: 999px;
            background: #f2f8e6;
            color: #000000;
            font-size: 0.76rem;
            font-weight: 650;
        }
        .status-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #91c83e;
        }
        .panel-heading {
            margin: 0 0 0.25rem;
            color: var(--ink);
            font-size: 1.08rem;
            font-weight: 700;
        }
        .panel-description {
            margin-bottom: 1.1rem;
            color: var(--muted);
            font-size: 0.87rem;
            line-height: 1.5;
        }
        .empty-state {
            margin-top: 1.1rem;
            padding: 1.5rem;
            border: 1px solid var(--line);
            border-radius: 22px;
            background: var(--surface);
            box-shadow: 0 10px 28px rgba(30, 45, 16, 0.035);
        }
        .empty-mark {
            display: grid;
            width: 38px;
            height: 38px;
            margin-bottom: 0.8rem;
            place-items: center;
            border-radius: 13px;
            background: #f2f8e6;
            color: #000000;
            font-size: 1rem;
            font-weight: 700;
        }
        .empty-title {
            margin-bottom: 0.25rem;
            color: var(--ink);
            font-size: 1.12rem;
            font-weight: 700;
        }
        .empty-copy {
            max-width: 600px;
            margin-bottom: 1.25rem;
            color: var(--muted);
            font-size: 0.88rem;
            line-height: 1.6;
        }
        .step-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.8rem;
            margin-top: 1.2rem;
        }
        .step-card {
            min-height: 128px;
            padding: 1rem;
            border: 1px solid #e8ecdf;
            border-radius: 16px;
            background: #fcfdf9;
        }
        .step-number {
            margin-bottom: 0.65rem;
            color: #64704f;
            font-size: 0.7rem;
            font-weight: 800;
            letter-spacing: 0.12em;
        }
        .step-title {
            margin-bottom: 0.25rem;
            font-size: 0.91rem;
            font-weight: 750;
        }
        .step-copy {
            font-size: 0.79rem;
            line-height: 1.5;
        }
        div.stButton > button[kind="primary"] {
            min-height: 2.9rem;
            border: 0;
            border-radius: 12px;
            background: var(--accent);
            font-weight: 650;
            transition: background 120ms ease, transform 120ms ease;
        }
        div.stButton > button[kind="primary"]:hover {
            border: 0;
            background: var(--accent-dark);
            transform: translateY(-1px);
        }
        div[data-baseweb="input"] > div,
        div[data-baseweb="textarea"] > div,
        div[data-baseweb="select"] > div {
            border-color: #d7deea;
            border-radius: 10px;
        }
        @media (max-width: 768px) {
            [data-testid="stMainBlockContainer"] {
                padding: 1.35rem 1rem 2rem;
            }
            .hero-shell {
                min-height: 0;
                padding: 1.6rem;
            }
            .page-heading {
                font-size: 2.25rem;
            }
            .hero-art {
                display: none;
            }
            .step-grid {
                grid-template-columns: 1fr;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main():
    apply_styles()

    with st.sidebar:
        st.markdown(
            """
            <div class="brand">
                <div class="brand-mark">P</div>
                <div>
                    <div class="brand-name">PULSE</div>
                    <div class="brand-caption">AI data workspace</div>
                </div>
            </div>
            <div class="sidebar-label">Workspace</div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("### Your workspace")
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=["csv", "xlsx", "db"],
            help="Upload a CSV, Excel workbook, or SQLite database.",
        )
        table_name = None

        if uploaded_file and uploaded_file.name.lower().endswith(".db"):
            table_name = st.text_input(
                "SQLite table name",
                placeholder="e.g. sales",
                help="Enter the table to load from this database.",
            )

        st.markdown("---")
        st.caption("Supported formats")
        st.markdown("`CSV`  `XLSX`  `SQLite`")
        st.markdown(
            '<div class="brand-caption">Upload a dataset to preview and explore it.</div>',
            unsafe_allow_html=True,
        )

    df = None
    load_error = None
    if uploaded_file:
        file_extension = uploaded_file.name.rsplit(".", 1)[-1].lower()
        try:
            if file_extension == "csv":
                df = pd.read_csv(uploaded_file)
            elif file_extension == "xlsx":
                df = pd.read_excel(uploaded_file)
            elif file_extension == "db" and table_name:
                conn = sqlite3.connect(uploaded_file)
                try:
                    df = pd.read_sql(f"SELECT * FROM {table_name}", conn)
                finally:
                    conn.close()
        except Exception as e:
            load_error = str(e)

    if df is None:
        hero_heading = "Your data has a story.<br>Let's find it."
        hero_description = "Bring your files into one workspace and turn everyday questions into clear, useful insights."
        hero_label = "A smarter way to explore data"
    else:
        hero_heading = "Your data, in focus."
        hero_description = "Explore your dataset and ask better questions with an AI-powered analysis workspace."
        hero_label = "Your analytics workspace"

    st.markdown(
        f"""
        <div class="hero-shell">
            <div class="hero-content">
                <div class="hero-pill"><span class="hero-dot"></span>{hero_label}</div>
                <h1 class="page-heading">{hero_heading}</h1>
                <div class="page-description">{hero_description}</div>
                <div class="hero-meta">
                    <span>CSV, Excel, and SQLite</span>
                    <span class="hero-meta-separator"></span>
                    <span>Ask questions in plain language</span>
                </div>
            </div>
            <div class="hero-art"><div class="hero-art-mark">P</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if load_error:
        st.error(f"Unable to load this dataset: {load_error}")

    if df is None:
        if uploaded_file and uploaded_file.name.lower().endswith(".db") and not table_name:
            message = "Enter a SQLite table name in the sidebar to load your data."
        else:
            message = "Upload a CSV, Excel, or SQLite file from the sidebar to see a preview and start an AI-powered analysis."
        st.markdown(
            f"""
            <div class="empty-state">
                <div class="empty-mark">+</div>
                <div class="empty-title">Get started in three steps</div>
                <div class="empty-copy">{message}</div>
                <div class="step-grid">
                    <div class="step-card">
                        <div class="step-number">STEP 01</div>
                        <div class="step-title">Bring your data</div>
                        <div class="step-copy">Upload a spreadsheet or connect a SQLite file from the sidebar.</div>
                    </div>
                    <div class="step-card">
                        <div class="step-number">STEP 02</div>
                        <div class="step-title">Ask a question</div>
                        <div class="step-copy">Describe what you want to understand in everyday language.</div>
                    </div>
                    <div class="step-card">
                        <div class="step-number">STEP 03</div>
                        <div class="step-title">Explore the answer</div>
                        <div class="step-copy">Review a useful summary or visualization, then keep exploring.</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    row_count, column_count = df.shape
    metrics = st.columns(3)
    metrics[0].metric("Records", f"{row_count:,}")
    metrics[1].metric("Fields", f"{column_count:,}")
    metrics[2].metric("Source file", uploaded_file.name)

    preview_col, analyst_col = st.columns([1.35, 0.9], gap="large")
    with preview_col:
        with st.container(border=True):
            st.markdown('<div class="panel-heading">Dataset preview</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="panel-description">A quick look at the rows and fields in your data.</div>',
                unsafe_allow_html=True,
            )
            st.dataframe(df.head(100), use_container_width=True, height=440, hide_index=True)
            st.caption(f"Showing {min(row_count, 100):,} of {row_count:,} rows")

    with analyst_col:
        with st.container(border=True):
            st.markdown(
                '<div class="status-pill"><span class="status-dot"></span> AI-powered analysis</div>',
                unsafe_allow_html=True,
            )
            st.markdown('<div class="panel-heading">Ask your data</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="panel-description">Ask a question or describe a chart you want to explore.</div>',
                unsafe_allow_html=True,
            )
            user_input = st.text_area(
                "Your question",
                placeholder="For example: Compare monthly sales by region",
                height=120,
                label_visibility="collapsed",
            )
            analyze_clicked = st.button("Analyze dataset", type="primary", use_container_width=True)

            if analyze_clicked and not user_input.strip():
                st.warning("Enter a question to get started.")

            if analyze_clicked and user_input.strip():
                llm = init_llm()
                if not llm:
                    return

                try:
                    smart_df = SmartDataframe(
                        df,
                        config={
                            "llm": llm,
                            "enable_cache": False,
                            "verbose": True,
                            "enable_plot": False,
                            "custom_config": {
                                "matplotlib": {
                                    "figsize": (96, 64)
                                }
                            },
                        },
                    )
                except Exception as e:
                    st.error(f"Error initializing SmartDataframe: {e}")
                    return

                image_path = "exports/charts/temp_chart.png"
                with st.spinner("Analyzing your dataset..."):
                    try:
                        improved_prompt = improve_prompt(llm, user_input, df.columns.tolist())
                        answer = smart_df.chat(improved_prompt)

                        if is_visualization(answer):
                            if os.path.exists(image_path):
                                st.image(image_path, caption="Generated visualization", use_container_width=True)
                            else:
                                st.warning("Visualization generated but could not be displayed.")
                        elif is_meaningful_text(answer):
                            st.markdown("**Analysis**")
                            st.write(answer)
                        else:
                            st.warning("The analysis did not return a usable result. Trying a fallback response...")
                            fallback_response = chatbot_fallback(llm, user_input, df.columns.tolist())
                            st.write(fallback_response)
                            if not is_meaningful_text(fallback_response):
                                st.warning("The fallback was not useful. Asking the assistant directly...")
                                st.write(llm_direct_chat(llm, user_input))

                    except NoCodeFoundError as e:
                        st.warning(f"PandasAI could not generate code: {e}. Retrying with a clearer prompt...")
                        improved_prompt = improve_prompt(llm, user_input, df.columns.tolist())
                        st.caption(f"Refined question: {improved_prompt}")
                        try:
                            retry_answer = smart_df.chat(improved_prompt)
                            if is_visualization(retry_answer):
                                if os.path.exists(image_path):
                                    st.image(image_path, caption="Generated visualization", use_container_width=True)
                                else:
                                    st.warning("Visualization generated but could not be displayed.")
                            elif is_meaningful_text(retry_answer):
                                st.markdown("**Analysis**")
                                st.write(retry_answer)
                            else:
                                fallback_response = chatbot_fallback(llm, user_input, df.columns.tolist())
                                st.write(fallback_response)
                                if not is_meaningful_text(fallback_response):
                                    st.write(llm_direct_chat(llm, user_input))
                        except Exception as retry_e:
                            st.warning(f"Retry error: {retry_e}. Using a fallback response...")
                            fallback_response = chatbot_fallback(llm, user_input, df.columns.tolist())
                            st.write(fallback_response)
                            if not is_meaningful_text(fallback_response):
                                st.write(llm_direct_chat(llm, user_input))

                    except Exception as e:
                        st.warning(f"Analysis error: {e}. Using a fallback response...")
                        fallback_response = chatbot_fallback(llm, user_input, df.columns.tolist())
                        st.write(fallback_response)
                        if not is_meaningful_text(fallback_response):
                            st.write(llm_direct_chat(llm, user_input))

if __name__ == "__main__":
    main()