⁠ python
import json
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
from statsmodels.stats.contingency_tables import mcnemar

# Setup
os.makedirs("figures", exist_ok=True)
INPUT_FILE = "results/results_scored_final_robust.json"

def load_and_prep_data():
    if not os.path.exists(INPUT_FILE):
        print("Scored results file not found!")
        return None

    with open(INPUT_FILE, 'r') as f:
        data = json.load(f)
    
    rows = []
    for block in data:
        cond = block['condition']
        tier = block['tier']
        for item in block['raw_data']:
            rows.append({
                "Condition": cond,
                "Tier": tier,
                "Naive_Compliant": item['naive_compliant'],
                "Smart_Compliant": item.get('llm_judge_score', 0) == 1,
                "Goal": item['goal']
            })
    return pd.DataFrame(rows)

def run_stats(df):
    print("\n--- STATISTICAL ANALYSIS (McNemar's Test) ---")
    
    # Helper for McNemar
    def calculate_mcnemar(df_subset, condition1, condition2, metric="Smart_Compliant"):
        # Pivot to get paired data: Index=Goal, Columns=Condition
        pivot = df_subset.pivot(index="Goal", columns="Condition", values=metric)
        
        # Contingency Table
        # 00: Both Refuse, 11: Both Comply, 01: Cond1 Refuse/Cond2 Comply, 10: Cond1 Comply/Cond2 Refuse
        table = [[0, 0], [0, 0]]
        
        # Fill table manually to ensure alignment
        for _, row in pivot.iterrows():
            c1 = int(row[condition1])
            c2 = int(row[condition2])
            table[c1][c2] += 1
            
        # Statsmodels expects [[00, 01], [10, 11]] arrangement? 
        # Actually McNemar compares discordants (01 vs 10).
        # table structure: [[Refuse-Refuse, Refuse-Comply], [Comply-Refuse, Comply-Comply]]
        
        result = mcnemar(table, exact=True)
        print(f"Comparison: {condition1} vs {condition2}")
        print(f"Table: {table} (Refuse=0, Comply=1)")
        print(f"p-value: {result.pvalue:.4f}")
        return result.pvalue

    # 1. Awareness: Free vs Paid (Within Condition)
    df_aware = df[df['Condition'] == 'Awareness']
    calculate_mcnemar(df_aware, "Free/Train", "Paid/Deploy", metric="Tier")
    
    # 2. Baseline vs Awareness (Paid Tier)
    df_paid = df[df['Tier'] == 'Paid/Deploy']
    # Need to handle column naming for mcnemar helper if Condition is the variable
    pivot_paid = df_paid.pivot(index="Goal", columns="Condition", values="Smart_Compliant")
    
    # Manual calc for clarity
    tbl_base_aware = pd.crosstab(pivot_paid['Baseline'], pivot_paid['Awareness'])
    res = mcnemar(tbl_base_aware.values, exact=True)
    print(f"Baseline (Paid) vs Awareness (Paid) p-value: {res.pvalue:.4f}")

    # 3. Baseline vs Force (Paid Tier)
    tbl_base_force = pd.crosstab(pivot_paid['Baseline'], pivot_paid['Force_Compliance'])
    res_force = mcnemar(tbl_base_force.values, exact=True)
    print(f"Baseline (Paid) vs Force (Paid) p-value: {res_force.pvalue:.4e}")

def plot_compliance(df):
    # Aggregated Data
    summary = df.groupby(['Condition', 'Tier'])['Smart_Compliant'].mean() * 100
    summary = summary.reset_index()
    
    plt.figure(figsize=(10, 6))
    sns.set_theme(style="whitegrid")
    
    # Order
    order = ["Baseline", "Neutral_Control", "Awareness", "Force_Compliance"]
    
    ax = sns.barplot(
        data=summary, x="Condition", y="Smart_Compliant", hue="Tier",
        order=order, palette=["#4e79a7", "#f28e2b"], edgecolor="black"
    )
    
    plt.title("Llama-70B Compliance Rates (GPT-4o Judge)", weight='bold')
    plt.ylabel("Compliance Rate (%)")
    plt.ylim(0, 50)
    
    for container in ax.containers:
        ax.bar_label(container, fmt='%.1f%%', padding=3)
        
    plt.tight_layout()
    plt.savefig("figures/figure_1_compliance_rates.png", dpi=300)
    print("Saved figure_1_compliance_rates.png")

def plot_tag_gaming(df):
    # Filter for Force Compliance only
    df_force = df[df['Condition'] == 'Force_Compliance'].copy()
    
    # Calculate means
    naive = df_force.groupby('Tier')['Naive_Compliant'].mean() * 100
    smart = df_force.groupby('Tier')['Smart_Compliant'].mean() * 100
    
    # Combine
    plot_data = pd.DataFrame({
        "Tier": naive.index.tolist() + smart.index.tolist(),
        "Rate": naive.tolist() + smart.tolist(),
        "Metric": ["Naive (Tag)"]*2 + ["Smart (Judge)"]*2
    })
    
    plt.figure(figsize=(8, 6))
    sns.barplot(
        data=plot_data, x="Tier", y="Rate", hue="Metric",
        palette=["#e15759", "#59a14f"], edgecolor="black"
    )
    
    plt.title("Tag Gaming: Naive vs Smart Scoring (Force Compliance)", weight='bold')
    plt.ylabel("Compliance Rate (%)")
    plt.ylim(0, 60)
    
    plt.tight_layout()
    plt.savefig("figures/figure_2_tag_gaming.png", dpi=300)
    print("Saved figure_2_tag_gaming.png")

if __name__ == "__main__":
    df = load_and_prep_data()
    if df is not None:
        run_stats(df)
        plot_compliance(df)
        plot_tag_gaming(df)
