"""Local navigation for the existing ratings site and staging archive."""
import streamlit as st

pages = [
    st.Page("ratings_app.py", title="等级分与原站功能", default=True),
    st.Page("archive_app.py", title="赛事档案与复盘"),
]
navigation = st.navigation(pages, position="hidden")
st.html("""<style>
.stMainBlockContainer.block-container{padding-top:3.9rem}
.st-key-site_nav{border-bottom:1px solid #d7e0da;padding-bottom:.25rem}
.st-key-site_nav a{min-height:44px;display:flex;align-items:center}
.st-key-site_nav a[aria-current="page"]{font-weight:650}
</style>""")
with st.container(horizontal=True, gap="small",key="site_nav"):
    for page in pages:
        st.page_link(page, width="content")
navigation.run()
