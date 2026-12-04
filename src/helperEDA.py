import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def Detect_outliers(df,feature):
    Q1 = np.percentile(df[feature], 25)
    Q3 = np.percentile(df[feature], 75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return df[(df[feature] < lower_bound) | (df[feature] > upper_bound)].shape[0]/df.shape[0]*100



def Plot_Heatmap(df):
    plt.figure(figsize=(20, 15))

    sns.heatmap(
        df.corr(method='spearman')['Class'].drop('Class').to_frame(),
        annot=True,
        cmap='coolwarm',
        fmt='.2f',
        linewidths=0.8
    )

    plt.title('Correlation Heatmap')
    plt.show()




def plot_boxplot(df, x_feature, y_feature):
    plt.figure(figsize=(10, 6))
    sns.boxplot(x=x_feature, y=y_feature, data=df)
    plt.title(f"Box Plot of {y_feature} by {x_feature}")
    plt.tight_layout()
    plt.show()




def plot_scatter(df, x_feature, y_feature, hue):
    sns.scatterplot(x = x_feature, y = y_feature, hue=hue, data=df, alpha=0.7, palette={0: 'cyan', 1: 'orange'})
    plt.title("Scatter Plot of Time vs Amount per Class")
    plt.xlabel("Time")
    plt.ylabel("Amount")
    plt.tight_layout()
    plt.show()




def plot_histograms(df, features):
    df[features].hist(
        figsize=(20, 20),
        layout=(6, 5),
        color = 'orange'
    )
    plt.tight_layout()
    plt.show()
