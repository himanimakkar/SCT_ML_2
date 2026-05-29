import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Mall Customer Segmentation Dashboard",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>

/* Entire App Background */
.stApp {
    background-color: #f5f7ff;
}

/* Main Layout */
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 1rem;
    padding-left: 2rem;
    padding-right: 2rem;
}

/* Titles */
h1 {
    color: #4f46e5;
    font-weight: 700;
}

h2, h3 {
    color: #4338ca;
}

/* Normal Text */
p, label, div {
    color: #111827;
}

/* Metric Cards */
[data-testid="stMetric"] {
    background: white;
    border-radius: 18px;
    padding: 18px;
    border: 1px solid #e5e7eb;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.05);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #eef2ff;
    border-right: 1px solid #dbeafe;
}

/* Sidebar Text */
section[data-testid="stSidebar"] * {
    color: #111827 !important;
}

/* Buttons */
div.stButton > button {
    background-color: #6366f1;
    color: white;
    border-radius: 10px;
    border: none;
}

/* Tables */
[data-testid="stDataFrame"] {
    background-color: white;
    border-radius: 12px;
    padding: 8px;
}

/* Alert Boxes */
.stAlert {
    border-radius: 14px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- LOAD DATA ----------------
df = pd.read_csv("Mall_Customers.csv")

# ---------------- SIDEBAR ----------------
st.sidebar.title("🛍️ Dashboard")

section = st.sidebar.radio(
    "Navigation",
    ["Overview", "Elbow Method", "Clusters", "Insights"]
)

# Dynamic cluster slider
n_clusters = st.sidebar.slider(
    "Select Number of Clusters",
    min_value=2,
    max_value=10,
    value=5
)

st.sidebar.markdown("---")

st.sidebar.info(
    """
    ### About Dataset
    
    This dataset contains:
    
    - Customer Age
    - Gender
    - Annual Income
    - Spending Score
    
    Used for customer segmentation using K-Means Clustering.
    """
)

# ---------------- TITLE ----------------
st.title("🛒 Mall Customer Segmentation Dashboard")

st.write(
    """
    Analyze customer purchasing behavior using 
    **K-Means Clustering** based on:
    
    - Annual Income
    - Spending Score
    """
)

# ---------------- METRICS ----------------
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Customers", len(df))

with col2:
    st.metric("Clusters", n_clusters)

with col3:
    st.metric(
        "Income Range",
        f"{df['Annual Income (k$)'].min()}k - {df['Annual Income (k$)'].max()}k"
    )

with col4:
    st.metric(
        "Spending Score",
        f"{df['Spending Score (1-100)'].min()} - {df['Spending Score (1-100)'].max()}"
    )

# ---------------- DATA PREPARATION ----------------
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# ---------------- ELBOW METHOD ----------------
wcss = []

for i in range(1, 11):

    kmeans = KMeans(
        n_clusters=i,
        init='k-means++',
        random_state=42
    )

    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

# ---------------- FINAL MODEL ----------------
kmeans = KMeans(
    n_clusters=n_clusters,
    init='k-means++',
    random_state=42
)

y_kmeans = kmeans.fit_predict(X)

df['Cluster'] = y_kmeans

# ---------------- OVERVIEW ----------------
if section == "Overview":

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📋 Dataset Preview")
        st.dataframe(df.head(10))

    with col2:
        st.subheader("📈 Elbow Method")

        fig1, ax1 = plt.subplots(figsize=(5,3))

        ax1.plot(range(1, 11), wcss, marker='o', color='#6C63FF')

        ax1.set_xlabel("Number of Clusters")
        ax1.set_ylabel("WCSS")

        st.pyplot(fig1)

# ---------------- CLUSTERS ----------------
elif section == "Clusters":

    st.subheader("🎯 Customer Segments")

    fig2, ax2 = plt.subplots(figsize=(8,5))

    colors = [
        '#6C63FF',
        '#FF6584',
        '#00B894',
        '#FDCB6E',
        '#0984E3',
        '#E17055',
        '#A29BFE',
        '#00CEC9',
        '#D63031',
        '#2D3436'
    ]

    for i in range(n_clusters):

        cluster = df[df['Cluster'] == i]

        ax2.scatter(
            cluster['Annual Income (k$)'],
            cluster['Spending Score (1-100)'],
            s=70,
            c=colors[i],
            label=f'Cluster {i+1}'
        )

    # Centroids
    ax2.scatter(
        kmeans.cluster_centers_[:, 0],
        kmeans.cluster_centers_[:, 1],
        s=250,
        c='black',
        marker='X',
        label='Centroids'
    )

    ax2.set_xlabel("Annual Income (k$)")
    ax2.set_ylabel("Spending Score")

    ax2.legend()

    st.pyplot(fig2)

    st.subheader("📊 Clustered Customer Data")

    st.dataframe(df)

# ---------------- ELBOW METHOD ----------------
elif section == "Elbow Method":

    st.subheader("📈 Optimal Cluster Detection")

    st.write(
        """
        The Elbow Method helps identify the optimal number 
        of clusters by comparing WCSS values.
        """
    )

    fig3, ax3 = plt.subplots(figsize=(8,5))

    ax3.plot(
        range(1, 11),
        wcss,
        marker='o',
        color='#9D4EDD'
    )

    ax3.set_xlabel("Number of Clusters")
    ax3.set_ylabel("WCSS")

    st.pyplot(fig3)

# ---------------- INSIGHTS ----------------
elif section == "Insights":

    st.subheader("💡 Business Insights")

    col1, col2 = st.columns(2)

    with col1:

        st.success(
            """
            ### 🟢 Premium Customers
            
            High income and high spending customers.
            
            These customers generate maximum revenue.
            """
        )

        st.warning(
            """
            ### 🟡 Careful Spenders
            
            High income but low spending.
            
            Need targeted marketing and engagement.
            """
        )

    with col2:

        st.info(
            """
            ### 🔵 Regular Customers
            
            Average income and average spending behavior.
            """
        )

        st.error(
            """
            ### 🔴 Budget Customers
            
            Low income and low spending customers.
            """
        )

# ---------------- FOOTER ----------------
st.markdown("---")

st.caption(
    "Built with Streamlit, Pandas, Matplotlib and Scikit-Learn"
)