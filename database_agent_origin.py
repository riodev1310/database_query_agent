import streamlit as st
import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker
from langchain_openai import ChatOpenAI
import pandas as pd
import matplotlib.pyplot as plt
import re
# from typing_extensions import TypedDict  
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END
from tools.schema_tools import *
from state.agent_state import *
from graph.main_workflow import app
from tools.chart_tools import *

# Load environment variables
load_dotenv()

st.set_page_config(page_title="Data Analysis Agent", page_icon=":robot_face:", layout="wide")
# Initialize session state
if "schema" not in st.session_state:
    st.session_state.schema = None
if "engine" not in st.session_state:
    st.session_state.engine = None
if "SessionLocal" not in st.session_state:
    st.session_state.SessionLocal = None

# Sidebar for database connection
st.sidebar.header("Database Connection")
db_type = st.sidebar.selectbox("Database Type", ["postgresql", "mysql"])
host = st.sidebar.text_input("Host", value="localhost")
username = st.sidebar.text_input("Username")
password = st.sidebar.text_input("Password", type="password")
port = st.sidebar.text_input("Port")
database = st.sidebar.text_input("Database Name")

# Button to connect to database
if st.sidebar.button("Connect to Database"):
    try:
        if db_type == "postgresql":
            db_url = f"postgresql://{username}:{password}@{host}:{port}/{database}"
        elif db_type == "mysql":
            db_url = f"mysql+pymysql://{username}:{password}@{host}:{port}/{database}"

        # Create engine and session
        st.session_state.engine = create_engine(db_url)
        st.session_state.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=st.session_state.engine)

        # Get schema
        # def get_database_schema(engine):
        #     inspector = inspect(engine)
        #     schema = ""
        #     for table_name in inspector.get_table_names():
        #         schema += f"Table: {table_name}\n"
        #         for column in inspector.get_columns(table_name):
        #             col_name = column["name"]
        #             col_type = str(column["type"])
        #             if column.get("primary_key"):
        #                 col_type += ", Primary Key"
        #             if column.get("foreign_keys"):
        #                 fk = list(column["foreign_keys"])[0]
        #                 col_type += f", Foreign Key to {fk.column.table.name}.{fk.column.name}"
        #             schema += f"- {col_name}: {col_type}\n"
        #         schema += "\n"
        #     return schema

        st.session_state.schema = get_database_schema(st.session_state.engine)
        st.sidebar.success("Connected to database and schema retrieved!")
    except Exception as e:
        st.sidebar.error(f"Failed to connect: {str(e)}")

# Main interface
st.title(":robot_face: Database Query Assistant")

# # Initialize LLM
# llm = ChatOpenAI(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY"), temperature=0.5)

# Agent state and related classes
# class AgentState(TypedDict):
#     question: str
#     sql_query: str
#     query_result: str
#     query_rows: list
#     attempts: int
#     relevance: str
#     sql_error: bool

# class CheckRelevance(BaseModel):
#     relevance: str = Field(
#         description="Indicates whether the question is related to the database schema. 'relevant' or 'not_relevant'."
#     )

# class ConvertToSQL(BaseModel):
#     sql_query: str = Field(
#         description="The SQL query corresponding to the user's natural language question."
#     )

# # Workflow functions (adapted to use session_state.schema)
# def check_relevance(state: AgentState):
#     question = state["question"]
#     schema = st.session_state.schema
#     system = """You are an assistant that determines whether a given question is related to the following database schema.

# Schema:
# {schema}

# Respond with only "relevant" or "not_relevant".
# """.format(schema=schema)
#     human = f"Question: {question}"
#     check_prompt = ChatPromptTemplate.from_messages([("system", system), ("human", human)])
#     structured_llm = llm.with_structured_output(CheckRelevance)
#     relevance_checker = check_prompt | structured_llm
#     relevance = relevance_checker.invoke({})
#     state["relevance"] = relevance.relevance
#     return state

# def convert_nl_to_sql(state: AgentState):
#     question = state["question"]
#     schema = st.session_state.schema
#     system = """You are an assistant that converts natural language questions into SQL queries based on the following schema:

# {schema}

# The current question is '{question}'. Ensure that all query-related data is scoped to this question.

# Provide only the SQL query without any explanations. Alias columns appropriately to match the expected keys in the result.

# For example, alias 'food.name' as 'food_name' and 'food.price' as 'price'.
# """.format(schema=schema, question=question)
#     convert_prompt = ChatPromptTemplate.from_messages([("system", system), ("human", "Question: {question}")])
#     structured_llm = llm.with_structured_output(ConvertToSQL)
#     sql_generator = convert_prompt | structured_llm
#     result = sql_generator.invoke({"question": question})
#     state["sql_query"] = result.sql_query
#     return state

# def execute_sql(state: AgentState):
#     sql_query = state["sql_query"].strip()
#     session = st.session_state.SessionLocal()
#     try:
#         result = session.execute(text(sql_query))
#         if sql_query.lower().startswith("select"):
#             rows = result.fetchall()
#             columns = result.keys()
#             if rows:
#                 state["query_rows"] = [dict(zip(columns, row)) for row in rows]
#                 query_result = f"{len(state['query_rows'])} rows found."
#             else:
#                 state["query_rows"] = []
#                 query_result = "No results found"
#             state["query_result"] = query_result
#             state["sql_error"] = False
#         else:
#             session.commit()
#             state["query_result"] = "The action has been successfully completed."
#             state["sql_error"] = False
#     except Exception as e:
#         state["query_result"] = f"Error executing SQL query: {str(e)}"
#         state["sql_error"] = True
#     finally:
#         session.close()
#     return state

# def generate_human_readable_answer(state: AgentState):
#     sql = state["sql_query"]
#     result = state.get("query_rows", [])
#     sql_error = state.get("sql_error", False)
#     system = """You are an assistant that converts SQL query results into clear, natural language responses without including any identifiers like IDs."""
#     if sql_error:
#         generate_prompt = ChatPromptTemplate.from_messages([
#             ("system", system),
#             ("human", """SQL Query:\n{sql}\nResult:\n{result}\nFormulate a clear and understandable error message in a single sentence.""")
#         ])
#     elif sql.lower().startswith("select"):
#         if not result:
#             generate_prompt = ChatPromptTemplate.from_messages([
#                 ("system", system),
#                 ("human", """SQL Query:\n{sql}\nResult:\n{result}\nFormulate a clear and understandable answer to the original question in detail.""")
#             ])
#         else:
#             generate_prompt = ChatPromptTemplate.from_messages([
#                 ("system", system),
#                 ("human", """SQL Query:\n{sql}\nResult:\n{result}\nFormulate a clear and understandable answer to the original question in detail.""")
#             ])
#     else:
#         generate_prompt = ChatPromptTemplate.from_messages([
#             ("system", system),
#             ("human", """SQL Query:\n{sql}\nResult:\n{result}\nFormulate a clear and understandable confirmation message in detail.""")
#         ])
#     formatted_result = str(result)
#     input_prompt = {"sql": sql, "result": formatted_result}
#     human_response = generate_prompt | llm | StrOutputParser()
#     answer = human_response.invoke(input_prompt)
#     state["query_result"] = answer
#     return state

# def generate_funny_response(state: AgentState):
#     system = """You are a charming and funny assistant who responds in a playful manner."""
#     human_message = "I can not help with that, but doesn't asking questions make you come closer to the problem? You can always revise the data."
#     funny_prompt = ChatPromptTemplate.from_messages([("system", system), ("human", human_message)])
#     funny_response = funny_prompt | llm | StrOutputParser()
#     message = funny_response.invoke({})
#     state["query_result"] = message
#     return state

# def regenerate_query(state: AgentState):
#     question = state["question"]
#     system = """You are an assistant that reformulates an original question to enable more precise SQL queries."""
#     rewrite_prompt = ChatPromptTemplate.from_messages([
#         ("system", system),
#         ("human", f"Original Question: {question}\nReformulate the question to enable more precise SQL queries.")
#     ])
#     rewriter = rewrite_prompt | llm | StrOutputParser()
#     rewritten = rewriter.invoke({})
#     state["question"] = rewritten
#     state["attempts"] += 1
#     return state

# def end_max_iterations(state: AgentState):
#     state["query_result"] = "Please try again."
#     return state

# # Routing functions
# def relevance_router(state: AgentState):
#     return "convert_to_sql" if state["relevance"].lower() == "relevant" else "generate_funny_response"

# def execute_sql_router(state: AgentState):
#     return "generate_human_readable_answer" if not state.get("sql_error", False) else "regenerate_query"

# def check_attempts_router(state: AgentState):
#     return "convert_to_sql" if state["attempts"] < 3 else "end_max_iterations"

# # Drawing chart function
# def drawing_chart(question, result):
#     session = st.session_state.SessionLocal()
#     return_result = session.execute(text(result["sql_query"]))
#     all_results = return_result.fetchall()
#     session.close()

#     if not all_results:
#         return None

#     labels, values = zip(*all_results)

#     fig, ax = plt.subplots(figsize=(10, 6))

#     if len(all_results) > 10:
#         df = pd.DataFrame(all_results, columns=["Column 1", "Column 2"])
#         df = df.sort_values(by="Column 2", ascending=True).tail(10)
#         ax.barh(df["Column 1"], df["Column 2"])
#     elif "top" in question.lower():
#         top_n = 10
#         match = re.search(r'\d+', question)
#         top_n = int(match.group()) if match else 10
#         df = pd.DataFrame(all_results, columns=["Column 1", "Column 2"])
#         df = df.sort_values(by="Column 2", ascending=True).tail(top_n)
#         ax.barh(df["Column 1"], df["Column 2"])
#     elif 6 < len(all_results) <= 10:
#         ax.bar(labels, values)
#         plt.xticks(rotation=45)
#     else:
#         fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
#         ax1.bar(labels, values)
#         ax1.set_xticklabels(labels, rotation=45)
#         ax2.pie(values, labels=labels, autopct='%1.1f%%', startangle=90)
#         ax2.axis('equal')
#         plt.tight_layout()
#         return fig

#     plt.tight_layout()
#     return fig

# # Workflow setup
# workflow = StateGraph(AgentState)
# workflow.add_node("check_relevance", check_relevance)
# workflow.add_node("convert_to_sql", convert_nl_to_sql)
# workflow.add_node("execute_sql", execute_sql)
# workflow.add_node("generate_human_readable_answer", generate_human_readable_answer)
# workflow.add_node("generate_funny_response", generate_funny_response)
# workflow.add_node("regenerate_query", regenerate_query)
# workflow.add_node("end_max_iterations", end_max_iterations)

# workflow.add_conditional_edges("check_relevance", relevance_router, {
#     "convert_to_sql": "convert_to_sql",
#     "generate_funny_response": "generate_funny_response"
# })
# workflow.add_edge("convert_to_sql", "execute_sql")
# workflow.add_conditional_edges("execute_sql", execute_sql_router, {
#     "generate_human_readable_answer": "generate_human_readable_answer",
#     "regenerate_query": "regenerate_query"
# })
# workflow.add_conditional_edges("regenerate_query", check_attempts_router, {
#     "convert_to_sql": "convert_to_sql",
#     "end_max_iterations": "end_max_iterations"
# })
# workflow.add_edge("generate_human_readable_answer", END)
# workflow.add_edge("generate_funny_response", END)
# workflow.add_edge("end_max_iterations", END)
# workflow.set_entry_point("check_relevance")
# app = workflow.compile()

# Query input
if st.session_state.schema:
    question = st.text_input("Enter your question:")
    if st.button("Submit Question") and question:
        with st.spinner("Processing your question..."):
            initial_state = {
                "question": question,
                "sql_query": "",
                "query_result": "",
                "query_rows": [],
                "attempts": 0,
                "relevance": "",
                "sql_error": False
            }
            result = app.invoke(initial_state)

            # Display results
            st.subheader("Results")
            st.write("**Query Result:**")
            st.write(result["query_result"])

            st.write("**Query Rows:**")
            if result["query_rows"]:
                st.json(result["query_rows"])
            else:
                st.write("No rows returned.")

            # Display chart
            st.subheader("Chart")
            
            # session = st.session_state.SessionLocal()
            # return_result = session.execute(
            #     text(initial_state["sql_query"])
            # )
            
            # all_results = return_result.fetchall()
            # if all_results and len(all_results[0]) > 1:
            try: 
                fig = drawing_chart(question, result)
                if fig:
                    st.pyplot(fig)
                else:
                    st.write("No chart generated (no data returned).")
            except:
                st.write("No chart generated for single-column result.")
            
else:
    st.warning("Please connect to a database first using the sidebar.")