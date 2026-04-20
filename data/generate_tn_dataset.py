import pandas as pd
import random


def generate_tn_dataset(num_samples=2000, output_path='tn_policy_simulation_data.csv'):
    districts = ['Chennai', 'Coimbatore', 'Madurai', 'Trichy', 'Salem', 'Thanjavur', 'Erode', 'Vellore', 'Kanyakumari', 'Namakkal']
    occupations = ['Farmer', 'IT Professional', 'Small Business Owner', 'Government Employee', 'Daily Wage Laborer', 'Student', 'Unemployed', 'Retired']
    political_leanings = ['Pro-Incumbent', 'Opposition-Leaning', 'Neutral', 'Issue-Based']

    data = []
    for i in range(num_samples):
        age = random.randint(18, 75)
        district = random.choice(districts)

        if district in ['Chennai', 'Coimbatore']:
            occ = random.choices(occupations, weights=[5, 35, 20, 15, 5, 10, 5, 5])[0]
            income = random.randint(30000, 250000)
        else:
            occ = random.choices(occupations, weights=[40, 5, 15, 10, 20, 5, 2, 3])[0]
            income = random.randint(8000, 60000)

        sample = {
            'User_ID': f'TN_{i+1:04d}',
            'Age': age,
            'Gender': random.choice(['Male', 'Female', 'Non-Binary']),
            'District': district,
            'Setting': 'Urban' if district in ['Chennai', 'Coimbatore', 'Madurai'] else 'Rural',
            'Occupation': occ,
            'Monthly_Income_INR': income,
            'Education_Level': random.choice(['No Formal', 'School', 'Undergraduate', 'Postgraduate']),
            'Political_Leaning': random.choice(political_leanings),
            'Digital_Literacy_Score': random.randint(1, 10),
            'Primary_Concern': random.choice(['Inflation', 'Employment', 'Water Scarcity', 'Infrastructure', 'Social Justice']),
            'Prior_Sentiment_Index': round(random.uniform(-1, 1), 2)
        }
        data.append(sample)

    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False)
    return df


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Generate Tamil Nadu policy simulation synthetic dataset')
    parser.add_argument('--rows', type=int, default=2000, help='Number of rows to generate (default=2000)')
    parser.add_argument('--output', type=str, default='tn_policy_simulation_data.csv', help='Output CSV file path')

    args = parser.parse_args()
    df = generate_tn_dataset(args.rows, args.output)
    print(f'Dataset created: {len(df)} rows written to {args.output}')
