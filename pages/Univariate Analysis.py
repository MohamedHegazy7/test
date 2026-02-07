import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Set page configuration
st.set_page_config(page_title="Univariate Analysis", layout="wide")

st.title("🔍 Univariate Analysis")
st.markdown("Analysis of individual variables in the insurance dataset")
st.markdown("---")

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv('cleaned_df.csv', index_col=0)
    return df

df = load_data()

# ===== KEY PERFORMANCE INDICATORS =====
st.header("📊 Key Performance Indicators (KPIs)")

kpi_col1, kpi_col2, kpi_col3, kpi_col4, kpi_col5 = st.columns(5)

with kpi_col1:
    claim_rate = (df['claim_flag'].sum() / len(df)) * 100
    st.metric("Claim Rate (%)", f"{claim_rate:.2f}%")

with kpi_col2:
    avg_income = df['income'].mean()
    st.metric("Avg Income", f"${avg_income:,.0f}")

with kpi_col3:
    avg_age = df['age'].mean()
    st.metric("Avg Age", f"{avg_age:.1f} years")

with kpi_col4:
    avg_claim_amt = df['clm_amt'].mean()
    st.metric("Avg Claim Amount", f"${avg_claim_amt:,.0f}")

with kpi_col5:
    total_customers = len(df)
    st.metric("Total Customers", f"{total_customers:,}")

st.markdown("---")

# ===== NUMERIC VARIABLES ANALYSIS =====
st.header("📈 Numeric Variables Analysis")

numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()

# Remove index if it exists
numeric_cols = [col for col in numeric_cols if col != 'claim_flag']

tabs = st.tabs(["Distributions", "Summary Statistics", "Box Plots"])

with tabs[0]:
    st.subheader("Distribution Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        selected_numeric = st.selectbox("Select numeric variable", numeric_cols, key="dist")
    
    with col2:
        num_bins = st.slider("Number of bins", 10, 100, 30)
    
    fig = px.histogram(
        df, 
        x=selected_numeric, 
        nbins=num_bins,
        title=f"Distribution of {selected_numeric}",
        labels={selected_numeric: selected_numeric, 'count': 'Frequency'},
        color_discrete_sequence=['#1f77b4']
    )
    fig.update_layout(
        hovermode='x unified',
        xaxis_title=selected_numeric,
        yaxis_title="Count",
        template="plotly_white"
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Add statistics
    col_stats1, col_stats2, col_stats3, col_stats4 = st.columns(4)
    with col_stats1:
        st.metric("Mean", f"{df[selected_numeric].mean():.2f}")
    with col_stats2:
        st.metric("Median", f"{df[selected_numeric].median():.2f}")
    with col_stats3:
        st.metric("Std Dev", f"{df[selected_numeric].std():.2f}")
    with col_stats4:
        st.metric("Skewness", f"{df[selected_numeric].skew():.2f}")

with tabs[1]:
    st.subheader("Summary Statistics")
    
    summary_stats = df[numeric_cols].describe().T
    summary_stats['skewness'] = [df[col].skew() for col in numeric_cols]
    summary_stats['kurtosis'] = [df[col].kurtosis() for col in numeric_cols]
    
    st.dataframe(summary_stats, use_container_width=True)

with tabs[2]:
    st.subheader("Box Plot Analysis")
    
    selected_box = st.selectbox("Select variable for box plot", numeric_cols, key="box")
    
    fig = px.box(
        df, 
        y=selected_box,
        title=f"Box Plot of {selected_box}",
        color_discrete_sequence=['#2ca02c']
    )
    fig.update_layout(template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)
    
    # Calculate quartiles
    q1 = df[selected_box].quantile(0.25)
    q2 = df[selected_box].quantile(0.50)
    q3 = df[selected_box].quantile(0.75)
    iqr = q3 - q1
    
    col_q1, col_q2, col_q3, col_q4 = st.columns(4)
    with col_q1:
        st.metric("Q1 (25%)", f"{q1:.2f}")
    with col_q2:
        st.metric("Q2 (Median)", f"{q2:.2f}")
    with col_q3:
        st.metric("Q3 (75%)", f"{q3:.2f}")
    with col_q4:
        st.metric("IQR", f"{iqr:.2f}")

st.markdown("---")

# ===== CATEGORICAL VARIABLES ANALYSIS =====
st.header("🏷️ Categorical Variables Analysis")

categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

tabs_cat = st.tabs(["Bar Charts", "Value Counts"])

with tabs_cat[0]:
    st.subheader("Categorical Distribution")
    
    selected_cat = st.selectbox("Select categorical variable", categorical_cols, key="cat")
    
    value_counts = df[selected_cat].value_counts()
    
    fig = px.bar(
        x=value_counts.index,
        y=value_counts.values,
        title=f"Distribution of {selected_cat}",
        labels={'x': selected_cat, 'y': 'Count'},
        color=value_counts.values,
        color_continuous_scale='Viridis'
    )
    fig.update_layout(
        xaxis_title=selected_cat,
        yaxis_title="Count",
        template="plotly_white",
        showlegend=False
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Percentage breakdown
    st.write(f"**Percentage Breakdown of {selected_cat}:**")
    percentages = (value_counts / len(df) * 100).round(2)
    breakdown_df = pd.DataFrame({
        'Category': value_counts.index,
        'Count': value_counts.values,
        'Percentage': percentages.values
    })
    st.dataframe(breakdown_df, use_container_width=True)

with tabs_cat[1]:
    st.subheader("Value Counts Table")
    
    all_cat_counts = {}
    for col in categorical_cols:
        all_cat_counts[col] = df[col].nunique()
    
    # Display value counts for each categorical column
    for col in categorical_cols:
        with st.expander(f"**{col}** ({all_cat_counts[col]} unique values)"):
            counts_df = df[col].value_counts().reset_index()
            counts_df.columns = ['Value', 'Count']
            counts_df['Percentage'] = (counts_df['Count'] / len(df) * 100).round(2)
            st.dataframe(counts_df, use_container_width=True)

st.markdown("---")

# ===== CLAIM FLAG ANALYSIS =====
st.header("🎯 Claim Flag Analysis")

claim_col1, claim_col2, claim_col3 = st.columns(3)

with claim_col1:
    no_claims = (df['claim_flag'] == 0).sum()
    st.metric("No Claims", f"{no_claims:,}", f"{(no_claims/len(df)*100):.1f}%")

with claim_col2:
    claims = (df['claim_flag'] == 1).sum()
    st.metric("With Claims", f"{claims:,}", f"{(claims/len(df)*100):.1f}%")

with claim_col3:
    total_claim_value = df['clm_amt'].sum()
    st.metric("Total Claim Value", f"${total_claim_value:,.0f}")

# Pie chart for claim distribution
fig_pie = go.Figure(data=[go.Pie(
    labels=['No Claims', 'Claims'],
    values=[no_claims, claims],
    marker=dict(colors=['#90EE90', '#FF6B6B']),
    textposition='inside',
    textinfo='label+percent'
)])
fig_pie.update_layout(
    title="Claim Distribution",
    template="plotly_white"
)
st.plotly_chart(fig_pie, use_container_width=True)

st.markdown("---")

# ===== CORRELATION WITH CLAIM FLAG =====
st.header("🔗 Correlation with Claim Flag")

numeric_for_corr = df[numeric_cols].copy()
correlations = numeric_for_corr.corrwith(df['claim_flag']).sort_values(ascending=False)

fig_corr = px.bar(
    x=correlations.values,
    y=correlations.index,
    orientation='h',
    title="Correlation of Variables with Claim Flag",
    labels={'x': 'Correlation Coefficient', 'y': 'Variable'},
    color=correlations.values,
    color_continuous_scale='RdBu',
    color_continuous_midpoint=0
)
fig_corr.update_layout(template="plotly_white")
st.plotly_chart(fig_corr, use_container_width=True)

st.dataframe(
    pd.DataFrame({
        'Variable': correlations.index,
        'Correlation': correlations.values
    }),
    use_container_width=True
)

st.markdown("---")
st.markdown("*Last updated: 2026-02-08*")
