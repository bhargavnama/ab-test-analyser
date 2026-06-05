import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import sys

# Add parent directory to path so we can import our package
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ab_testing.experiment import ABExperiment
from ab_testing.power_analysis import PowerAnalysis

st.set_page_config(page_title="A/B Test Analyzer", layout="wide")

st.title("A/B Test Analyzer")
st.markdown("Upload your experiment data and get comprehensive statistical analysis.")

# --- SECTION 1: Data Input ---
st.header("1. Data Input")
uploaded_file = st.file_uploader("Upload CSV", type=['csv'])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write("Data Preview:")
    st.dataframe(df.head(10))
    st.write(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    
    col1, col2 = st.columns(2)
    with col1:
        group_col = st.selectbox("Select Group Column", df.columns, index=df.columns.tolist().index('group') if 'group' in df.columns else 0)
    with col2:
        outcome_col = st.selectbox("Select Outcome Column", df.columns, index=df.columns.tolist().index('converted') if 'converted' in df.columns else 0)
        
    unique_groups = df[group_col].dropna().unique()
    if len(unique_groups) == 2:
        control_label = st.selectbox("Control Group Label", unique_groups, index=0)
        treatment_label = st.selectbox("Treatment Group Label", unique_groups, index=1 if len(unique_groups) > 1 else 0)
        
        try:
            exp = ABExperiment(df, group_col=group_col, outcome_col=outcome_col, 
                               control_label=control_label, treatment_label=treatment_label)
            exp.validate()
            
            # --- SECTION 2: Summary Statistics ---
            st.header("2. Summary Statistics")
            summary_df = exp.summary()
            st.dataframe(summary_df)
            
            exp.run_tests()
            st.metric("Absolute Lift", f"{exp.results['absolute_lift']:.4f}")
            st.metric("Relative Lift", f"{exp.results['relative_lift']:.2%}")
            
            # --- SECTION 3: Statistical Test Results ---
            st.header("3. Statistical Test Results")
            
            col_t, col_chi = st.columns(2)
            
            with col_t:
                st.subheader("Two-Sample T-Test (Welch's)")
                t_res = exp.results['t_test_results']
                st.write(f"**T-Statistic:** {t_res['t_stat']:.4f}")
                st.write(f"**P-Value:** {t_res['p_value']:.4e}")
                st.write(f"**95% CI:** [{t_res['ci_lower']:.4f}, {t_res['ci_upper']:.4f}]")
                st.write(f"**Effect Size (Cohen's d):** {t_res['effect_size']:.4f}")
                
                if t_res['significant']:
                    st.success("Verdict: Statistically Significant (p < 0.05)")
                else:
                    st.error("Verdict: Not Statistically Significant (p >= 0.05)")
                    
            with col_chi:
                st.subheader("Chi-Square Test")
                chi_res = exp.results['chi_square_results']
                st.write(f"**Chi-Square Statistic:** {chi_res['chi2_stat']:.4f}")
                st.write(f"**P-Value:** {chi_res['p_value']:.4e}")
                st.write(f"**Degrees of Freedom:** {chi_res['dof']}")
                
                if chi_res['significant']:
                    st.success("Verdict: Statistically Significant (p < 0.05)")
                else:
                    st.error("Verdict: Not Statistically Significant (p >= 0.05)")
                    
            # --- SECTION 4: Power Analysis ---
            st.header("4. Power Analysis")
            col_p1, col_p2, col_p3 = st.columns(3)
            with col_p1:
                effect_size_input = st.slider("Effect Size (Cohen's d)", 0.01, 1.0, float(abs(t_res['effect_size'])) if abs(t_res['effect_size']) > 0 else 0.2, 0.01)
            with col_p2:
                alpha_input = st.slider("Alpha (Significance Level)", 0.01, 0.10, 0.05, 0.01)
            with col_p3:
                power_input = st.slider("Power", 0.70, 0.99, 0.80, 0.01)
                
            pa_result = PowerAnalysis.compute_sample_size(effect_size_input, alpha_input, power_input)
            st.info(f"**Required Sample Size per Group:** {pa_result['sample_size_per_group']}")
            
            st.subheader("Power Curve")
            effect_sizes_range = np.linspace(0.01, max(1.0, effect_size_input * 2), 50)
            fig = PowerAnalysis.plot_power_curve(effect_sizes_range, alpha_input, power_input)
            st.pyplot(fig)
            
            # --- SECTION 5: Sensitivity Analysis ---
            st.header("5. Sensitivity Analysis")
            col_s1, col_s2, col_s3 = st.columns(3)
            base_rate = summary_df.loc[summary_df[group_col] == control_label, 'conversion_rate'].values[0]
            with col_s1:
                base_rate_input = st.number_input("Base Conversion Rate", 0.0, 1.0, float(base_rate), format="%.4f")
            with col_s2:
                min_lift_input = st.number_input("Minimum Relative Lift (%)", 0.1, 100.0, 1.0) / 100.0
            with col_s3:
                max_lift_input = st.number_input("Maximum Relative Lift (%)", 0.1, 200.0, 10.0) / 100.0
                
            if min_lift_input < max_lift_input:
                sens_df = PowerAnalysis.sensitivity_analysis(base_rate_input, min_lift_input, max_lift_input)
                
                col_sd1, col_sd2 = st.columns(2)
                with col_sd1:
                    st.write("Sensitivity Data Table:")
                    st.dataframe(sens_df)
                with col_sd2:
                    st.write("Sensitivity Curve:")
                    fig_sens, ax_sens = plt.subplots()
                    ax_sens.plot(sens_df['relative_lift'] * 100, sens_df['sample_size_per_group'], marker='o')
                    ax_sens.set_xlabel("Relative Lift (%)")
                    ax_sens.set_ylabel("Required Sample Size (per group)")
                    ax_sens.set_title("Sample Size vs Lift")
                    ax_sens.grid(True)
                    st.pyplot(fig_sens)
            else:
                st.warning("Maximum lift must be greater than minimum lift.")
                
            # --- SECTION 6: Report ---
            st.header("6. Report")
            if st.button("Generate Report"):
                report_md = exp.generate_report()
                st.markdown(report_md)
                
                st.download_button(
                    label="Download Report as .md",
                    data=report_md,
                    file_name="ab_test_report.md",
                    mime="text/markdown"
                )
                
        except Exception as e:
            st.error(f"Error during validation/analysis: {str(e)}")
    else:
        st.error(f"Expected exactly 2 unique groups in '{group_col}', found {len(unique_groups)}.")
else:
    st.info("Please upload a CSV file to begin.")
