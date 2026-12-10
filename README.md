# Student Results Dashboard

A Streamlit app that trains a decision-tree classifier from student records, reports held-out test results, and predicts a result from entered student information.

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The app loads `decision_tree_students_1000_rows.xlsx` automatically when it is present locally. Otherwise, upload an `.xlsx` or `.csv` file in the app. The dataset must contain these columns:

- `Study_Hours_Per_Day`
- `Attendance_Percent`
- `Previous_Exam_Score`
- `Assignments_Completed_Out_Of_10`
- `Sleep_Hours_Per_Day`
- `Extracurricular_Activity`
- `Internet_Access`
- `Result`

`Student_ID` is optional and is included in downloadable test predictions when present.

## Deploy with GitHub and Streamlit Community Cloud

1. Create a GitHub repository. Do not commit the workbook, prediction CSVs, or other identifiable student data. These generated/data files are listed in `.gitignore`.
2. From this project folder, add only the app files and push them:

   ```powershell
   git init
   git add app.py requirements.txt README.md .gitignore
   git commit -m "Add Streamlit student results app"
   git branch -M main
   git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
   git push -u origin main
   ```

3. In [Streamlit Community Cloud](https://share.streamlit.io/), sign in with GitHub and choose **Create app**.
4. Select the repository and `main` branch, set the app file path to `app.py`, then deploy.
5. Since the student workbook is intentionally not pushed, upload an authorized dataset through the deployed app. Anyone with access to the app can upload data, so use only data approved for that purpose.

If Git is already initialized, skip `git init`. If the repository already has a remote, skip `git remote add origin` and use the correct remote URL.
