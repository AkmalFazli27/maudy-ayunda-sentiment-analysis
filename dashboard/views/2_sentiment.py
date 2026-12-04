"""sentiment: does the gap survive, and do the words explain it?"""
import plotly.graph_objects as go
import streamlit as st

from lib.artifacts import load
from lib.i18n import fmt_int, group_name, label_name, t

overview = load("overview")
sentiment = load("sentiment")
matrix = sentiment["matrix"]
keywords = sentiment["keyword_contrast"]
composition = {row["group"]: row for row in overview["composition"]}