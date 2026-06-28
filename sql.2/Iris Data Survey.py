import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
#Loading the dataset
penguins = pd.read_csv('Penguins Data.csv')
#Displaying the first few rows of the dataset
print(penguins.head())
#Summary statistics of the dataset
print(penguins.describe())
#Checking for missing values
print(penguins.isnull().sum())
#Visualizing the distribution of Species
sns.countplot(x='Species', data=penguins)
plt.title('Distribution of Penguin Species')
plt.show()
#Visualizing the relationship between bill length and bill depth
sns.scatterplot(x='Culmen Length (mm)', y='Culmen Depth (mm)', hue='Species', data=penguins)
plt.title('Bill Length vs Bill Depth')
plt.show()
#Visualizing the relationship between flipper length and body mass
sns.scatterplot(x='Flipper Length (mm)', y='Body Mass (g)', hue='Species', data=penguins)
plt.title('Flipper Length vs Body Mass')
plt.show()
#Visualizing the distribution of body mass for each Species
sns.boxplot(x='Species', y='Body Mass (g)', data=penguins)
plt.title('Body Mass Distribution by Species')
plt.show()
#Visualizing the distribution of flipper length for each Species
sns.boxplot(x='Species', y='Flipper Length (mm)', data=penguins)
plt.title('Flipper Length Distribution by Species')
plt.show()
#Visualizing the distribution of bill length for each Species
sns.boxplot(x='Species', y='Culmen Length (mm)', data=penguins)
plt.title('Bill Length Distribution by Species')
plt.show()
#Visualizing the distribution of bill depth for each Species
sns.boxplot(x='Species', y='Culmen Depth (mm)', data=penguins)
plt.title('Bill Depth Distribution by Species')
plt.show()