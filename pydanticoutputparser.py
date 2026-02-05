from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser , JsonOutputParser , PydanticOutputParser
from langchain_mistralai import ChatMistralAI
from typing import TypedDict
from pydantic import BaseModel, Field, EmailStr, HttpUrl, field_validator, ConfigDict
from typing import List, Optional, Dict
from datetime import date
from enum import Enum

# ============================================
# Enums for Better Type Safety
# ============================================

class EmploymentType(str, Enum):
    FULL_TIME = "Full-time"
    PART_TIME = "Part-time"
    CONTRACT = "Contract"
    FREELANCE = "Freelance"
    INTERNSHIP = "Internship"

class EducationLevel(str, Enum):
    HIGH_SCHOOL = "High School"
    ASSOCIATE = "Associate Degree"
    BACHELOR = "Bachelor's Degree"
    MASTER = "Master's Degree"
    PHD = "PhD"
    CERTIFICATION = "Certification"
    DIPLOMA = "Diploma"

class SkillLevel(str, Enum):
    BEGINNER = "Beginner"
    INTERMEDIATE = "Intermediate"
    ADVANCED = "Advanced"
    EXPERT = "Expert"

# ============================================
# Social Links & Portfolio Models
# ============================================

class SocialLinks(BaseModel):
    """Comprehensive social media and portfolio links"""
    linkedin: Optional[str] = Field(default=None, description="LinkedIn profile URL")
    github: Optional[str] = Field(default=None, description="GitHub profile URL")
    gitlab: Optional[str] = Field(default=None, description="GitLab profile URL")
    portfolio: Optional[str] = Field(default=None, description="Personal portfolio website URL")
    behance: Optional[str] = Field(default=None, description="Behance portfolio URL")
    dribbble: Optional[str] = Field(default=None, description="Dribbble portfolio URL")
    medium: Optional[str] = Field(default=None, description="Medium blog URL")
    dev_to: Optional[str] = Field(default=None, description="Dev.to profile URL")
    stack_overflow: Optional[str] = Field(default=None, description="Stack Overflow profile URL")
    twitter: Optional[str] = Field(default=None, description="Twitter/X profile URL")
    youtube: Optional[str] = Field(default=None, description="YouTube channel URL")
    instagram: Optional[str] = Field(default=None, description="Instagram profile URL")
    facebook: Optional[str] = Field(default=None, description="Facebook profile URL")
    kaggle: Optional[str] = Field(default=None, description="Kaggle profile URL")
    leetcode: Optional[str] = Field(default=None, description="LeetCode profile URL")
    hackerrank: Optional[str] = Field(default=None, description="HackerRank profile URL")
    codepen: Optional[str] = Field(default=None, description="CodePen profile URL")
    figma: Optional[str] = Field(default=None, description="Figma profile URL")
    website: Optional[str] = Field(default=None, description="Personal website URL")
    blog: Optional[str] = Field(default=None, description="Personal blog URL")
    other_links: Optional[List[str]] = Field(default=None, description="Any other professional links")

# ============================================
# Contact Information Model
# ============================================

class ContactInfo(BaseModel):
    """Detailed contact information"""
    email: EmailStr = Field(description="Primary email address")
    secondary_email: Optional[EmailStr] = Field(default=None, description="Secondary email address")
    phone: str = Field(description="Primary phone number")
    secondary_phone: Optional[str] = Field(default=None, description="Secondary phone number")
    location: Optional[str] = Field(default=None, description="City, State, Country")
    full_address: Optional[str] = Field(default=None, description="Complete address if provided")
    postal_code: Optional[str] = Field(default=None, description="ZIP/Postal code")
    willing_to_relocate: Optional[bool] = Field(default=None, description="Willing to relocate")
    preferred_work_location: Optional[str] = Field(default=None, description="Preferred work location or Remote")

# ============================================
# Skills Models
# ============================================

class Skill(BaseModel):
    """Individual skill with proficiency level"""
    name: str = Field(description="Skill name")
    level: Optional[SkillLevel] = Field(default=None, description="Proficiency level")
    years_of_experience: Optional[int] = Field(default=None, description="Years of experience with this skill")

class SkillCategory(BaseModel):
    """Categorized skills"""
    programming_languages: Optional[List[Skill]] = Field(default=None, description="Programming languages")
    frameworks_libraries: Optional[List[Skill]] = Field(default=None, description="Frameworks and libraries")
    databases: Optional[List[Skill]] = Field(default=None, description="Database technologies")
    tools_platforms: Optional[List[Skill]] = Field(default=None, description="Tools and platforms")
    cloud_devops: Optional[List[Skill]] = Field(default=None, description="Cloud and DevOps skills")
    soft_skills: Optional[List[str]] = Field(default=None, description="Soft skills")
    languages: Optional[Dict[str, str]] = Field(default=None, description="Spoken languages with proficiency")
    other_skills: Optional[List[Skill]] = Field(default=None, description="Other technical skills")

# ============================================
# Work Experience Models
# ============================================

class WorkExperience(BaseModel):
    """Detailed work experience"""
    job_title: str = Field(description="Job title/position")
    company: str = Field(description="Company name")
    company_website: Optional[str] = Field(default=None, description="Company website URL")
    employment_type: Optional[EmploymentType] = Field(default=None, description="Type of employment")
    location: Optional[str] = Field(default=None, description="Work location or Remote")
    start_date: str = Field(description="Start date (MM/YYYY or Month YYYY)")
    end_date: str = Field(description="End date or 'Present'")
    duration: Optional[str] = Field(default=None, description="Duration calculated (e.g., '2 years 3 months')")
    is_current: bool = Field(default=False, description="Currently working here")
    responsibilities: List[str] = Field(description="List of key responsibilities and achievements")
    technologies_used: Optional[List[str]] = Field(default=None, description="Technologies/tools used")
    key_achievements: Optional[List[str]] = Field(default=None, description="Major achievements")
    team_size: Optional[int] = Field(default=None, description="Team size if mentioned")

# ============================================
# Education Models
# ============================================

class Education(BaseModel):
    """Detailed education information"""
    degree: str = Field(description="Degree name (e.g., Bachelor of Science)")
    field_of_study: Optional[str] = Field(default=None, description="Major/Field of study")
    institution: str = Field(description="University/College name")
    location: Optional[str] = Field(default=None, description="Institution location")
    graduation_date: Optional[str] = Field(default=None, description="Graduation date (MM/YYYY)")
    start_date: Optional[str] = Field(default=None, description="Start date")
    gpa: Optional[str] = Field(default=None, description="GPA or grade")
    honors: Optional[List[str]] = Field(default=None, description="Honors, awards, scholarships")
    relevant_coursework: Optional[List[str]] = Field(default=None, description="Relevant courses")
    education_level: Optional[EducationLevel] = Field(default=None, description="Education level category")

# ============================================
# Certifications & Courses
# ============================================

class Certification(BaseModel):
    """Certification details"""
    name: str = Field(description="Certification name")
    issuing_organization: Optional[str] = Field(default=None, description="Issuing organization")
    issue_date: Optional[str] = Field(default=None, description="Issue date")
    expiry_date: Optional[str] = Field(default=None, description="Expiry date if applicable")
    credential_id: Optional[str] = Field(default=None, description="Credential ID")
    credential_url: Optional[str] = Field(default=None, description="Verification URL")
    does_not_expire: bool = Field(default=True, description="Whether certification expires")

# ============================================
# Projects
# ============================================

class Project(BaseModel):
    """Project details"""
    title: str = Field(description="Project title")
    description: str = Field(description="Project description")
    role: Optional[str] = Field(default=None, description="Your role in the project")
    technologies: Optional[List[str]] = Field(default=None, description="Technologies used")
    start_date: Optional[str] = Field(default=None, description="Start date")
    end_date: Optional[str] = Field(default=None, description="End date or 'Ongoing'")
    project_url: Optional[str] = Field(default=None, description="Live project URL")
    github_url: Optional[str] = Field(default=None, description="GitHub repository URL")
    demo_url: Optional[str] = Field(default=None, description="Demo URL")
    key_features: Optional[List[str]] = Field(default=None, description="Key features implemented")
    achievements: Optional[List[str]] = Field(default=None, description="Project achievements/impact")

# ============================================
# Publications & Research
# ============================================

class Publication(BaseModel):
    """Research publications"""
    title: str = Field(description="Publication title")
    authors: Optional[List[str]] = Field(default=None, description="List of authors")
    publication_venue: Optional[str] = Field(default=None, description="Journal/Conference name")
    publication_date: Optional[str] = Field(default=None, description="Publication date")
    doi: Optional[str] = Field(default=None, description="DOI number")
    url: Optional[str] = Field(default=None, description="Publication URL")
    citation_count: Optional[int] = Field(default=None, description="Number of citations")
    abstract: Optional[str] = Field(default=None, description="Publication abstract")

# ============================================
# Awards & Achievements
# ============================================

class Award(BaseModel):
    """Awards and achievements"""
    title: str = Field(description="Award title")
    issuer: Optional[str] = Field(default=None, description="Issuing organization")
    date: Optional[str] = Field(default=None, description="Award date")
    description: Optional[str] = Field(default=None, description="Award description")

# ============================================
# Volunteer Experience
# ============================================

class VolunteerExperience(BaseModel):
    """Volunteer work"""
    role: str = Field(description="Volunteer role")
    organization: str = Field(description="Organization name")
    cause: Optional[str] = Field(default=None, description="Cause or focus area")
    start_date: Optional[str] = Field(default=None, description="Start date")
    end_date: Optional[str] = Field(default=None, description="End date or 'Present'")
    description: Optional[str] = Field(default=None, description="Description of work")

# ============================================
# MAIN RESUME MODEL
# ============================================

class Resume(BaseModel):
    """Advanced comprehensive resume model"""
    
    # Basic Information
    name: str = Field(description="Full name of the candidate")
    professional_title: Optional[str] = Field(default=None, description="Current professional title/role")
    
    # Contact Information
    contact: ContactInfo = Field(description="Complete contact information")
    
    # Social Links & Portfolio
    social_links: Optional[SocialLinks] = Field(default=None, description="All social media and portfolio links")
    
    # Professional Summary
    summary: Optional[str] = Field(default=None, description="Professional summary or objective")
    career_objective: Optional[str] = Field(default=None, description="Career objective if different from summary")
    
    # Experience
    total_experience_years: Optional[int] = Field(default=None, description="Total years of professional experience")
    work_experience: Optional[List[WorkExperience]] = Field(default=None, description="List of work experiences")
    
    # Skills
    skills: Optional[SkillCategory] = Field(default=None, description="Categorized skills with proficiency levels")
    
    # Education
    education: Optional[List[Education]] = Field(default=None, description="Educational qualifications")
    
    # Certifications
    certifications: Optional[List[Certification]] = Field(default=None, description="Professional certifications")
    
    # Projects
    projects: Optional[List[Project]] = Field(default=None, description="Personal or professional projects")
    
    # Publications
    publications: Optional[List[Publication]] = Field(default=None, description="Research publications or articles")
    
    # Awards
    awards: Optional[List[Award]] = Field(default=None, description="Awards and recognitions")
    
    # Volunteer Work
    volunteer_experience: Optional[List[VolunteerExperience]] = Field(default=None, description="Volunteer work")
    
    # Additional Information
    hobbies: Optional[List[str]] = Field(default=None, description="Hobbies and interests")
    professional_memberships: Optional[List[str]] = Field(default=None, description="Professional associations")
    references: Optional[str] = Field(default=None, description="References information")
    
    # Preferences
    desired_salary: Optional[str] = Field(default=None, description="Expected salary range")
    notice_period: Optional[str] = Field(default=None, description="Notice period")
    availability: Optional[str] = Field(default=None, description="Availability to start")
    work_authorization: Optional[str] = Field(default=None, description="Work authorization status")
    
    # Metadata
    resume_last_updated: Optional[str] = Field(default=None, description="Last updated date")
    
    # Validators
    @field_validator('contact')
    @classmethod
    def validate_contact(cls, v):
        """Validate contact information"""
        if not v.email:
            raise ValueError("Email is required")
        return v
    
    @field_validator('total_experience_years')
    @classmethod
    def validate_experience(cls, v):
        """Validate experience years"""
        if v is not None and v < 0:
            raise ValueError("Experience cannot be negative")
        return v

parser = PydanticOutputParser(pydantic_object=Resume)
template =  PromptTemplate(
    template="""You are an expert resume parser. Extract ALL information from the resume below.

Resume Text:
{resume_text}

{format_instructions}

IMPORTANT Instructions:
- Extract ALL social media links (LinkedIn, GitHub, Kaggle, Medium, etc.)
- Categorize skills properly (programming languages, frameworks, databases, etc.)
- Include proficiency levels for skills when mentioned
- Extract all work experiences with technologies used
- Include all projects with GitHub/demo URLs
- Extract publications with DOI and URLs
- Be thorough and detailed
""",
    input_variables=["resume_text"],
    partial_variables={"format_instructions": parser.get_format_instructions()}
)

key = "Your Api here"

model = ChatMistralAI(
    model="mistral-large-latest",
    mistral_api_key= key,  # Direct key,
    temperature=0.7
)
resume = """SARAH ANDERSON
Data Scientist | Machine Learning Engineer

Email: sarah.anderson@email.com
Phone: +1-555-789-4561
Location: Seattle, Washington, USA
LinkedIn: https://linkedin.com/in/sarah-anderson-ds
GitHub: https://github.com/sarahanderson-ml
Portfolio: https://sarahanderson.ai
Kaggle: https://kaggle.com/sarahands
Medium: https://medium.com/@sarahanderson

PROFESSIONAL SUMMARY
Results-driven Data Scientist with 5+ years of experience in machine learning, statistical modeling, and data analytics. Expert in building end-to-end ML pipelines, deploying production models, and translating complex data insights into actionable business strategies. Proven track record of increasing revenue by 25% through predictive analytics and reducing operational costs by 30% using optimization algorithms.

TECHNICAL SKILLS

Programming Languages:
Python (Expert), R (Advanced), SQL (Advanced), Scala (Intermediate), Java (Intermediate)

Machine Learning & AI:
Supervised Learning, Unsupervised Learning, Deep Learning, NLP, Computer Vision, Reinforcement Learning, Time Series Forecasting, Recommendation Systems

ML Frameworks & Libraries:
TensorFlow, PyTorch, Keras, Scikit-learn, XGBoost, LightGBM, CatBoost, Hugging Face Transformers, spaCy, NLTK, OpenCV, Pandas, NumPy, SciPy

Big Data & Databases:
Apache Spark, Hadoop, Hive, MongoDB, PostgreSQL, MySQL, Cassandra, Redis, Elasticsearch

Cloud & MLOps:
AWS (SageMaker, EC2, S3, Lambda, Glue), Google Cloud Platform (Vertex AI, BigQuery), Azure ML, MLflow, Kubeflow, Docker, Kubernetes, Airflow

Data Visualization:
Tableau, Power BI, Matplotlib, Seaborn, Plotly, D3.js

Version Control & Collaboration:
Git, GitHub, GitLab, JIRA, Confluence

Soft Skills:
Problem Solving, Communication, Team Leadership, Stakeholder Management, Agile Methodologies

PROFESSIONAL EXPERIENCE

Senior Data Scientist
TechVision AI | Seattle, WA
Full-time | March 2021 - Present

- Led a team of 4 data scientists to develop a customer churn prediction model that reduced churn by 18% and saved $2.5M annually
- Designed and deployed an NLP-based sentiment analysis system processing 500K+ customer reviews daily, improving product feedback loop by 40%
- Built real-time recommendation engine using collaborative filtering and deep learning, increasing user engagement by 35% and revenue by $5M
- Implemented MLOps pipeline using MLflow and Kubernetes, reducing model deployment time from 2 weeks to 2 days
- Conducted A/B testing for ML models resulting in 22% improvement in conversion rates
- Mentored 3 junior data scientists and conducted weekly knowledge-sharing sessions
- Technologies: Python, TensorFlow, PyTorch, AWS SageMaker, Docker, Kubernetes, PostgreSQL, Spark

Machine Learning Engineer
DataDrive Solutions | San Francisco, CA
Full-time | June 2019 - February 2021

- Developed computer vision models for autonomous vehicle object detection achieving 94% accuracy using YOLO and Faster R-CNN
- Created time series forecasting models for demand prediction reducing inventory costs by 30%
- Built ETL pipelines processing 10TB+ data daily using Apache Spark and Airflow
- Optimized existing ML models improving inference speed by 60% through model quantization and pruning
- Collaborated with product teams to integrate ML models into production applications serving 2M+ users
- Presented technical findings to C-suite executives influencing strategic decisions
- Technologies: Python, PyTorch, OpenCV, AWS, Apache Spark, Airflow, MongoDB

Data Analyst
Insight Analytics Corp | San Jose, CA
Full-time | August 2017 - May 2019

- Performed exploratory data analysis on customer datasets identifying key business insights that drove $3M in additional revenue
- Created interactive dashboards using Tableau and Power BI for 15+ stakeholders across departments
- Conducted statistical hypothesis testing and A/B experiments to validate product features
- Built predictive models for sales forecasting with 85% accuracy using regression and ensemble methods
- Automated reporting processes reducing manual work by 70% using Python and SQL
- Technologies: Python, R, SQL, Tableau, Excel, PostgreSQL

Data Science Intern
AI Innovations Lab | Remote
Internship | May 2017 - August 2017

- Assisted in developing a chatbot using NLP techniques (LSTM, BERT) for customer service automation
- Performed data cleaning and preprocessing on datasets with 1M+ records
- Created data visualizations for research presentations and client meetings
- Participated in daily standups and sprint planning using Agile methodology
- Technologies: Python, TensorFlow, Keras, NLTK, Pandas

EDUCATION

Master of Science in Data Science
University of Washington | Seattle, WA
Graduated: May 2017 | GPA: 3.9/4.0
Thesis: "Deep Learning Approaches for Medical Image Segmentation"
Honors: Dean's List (All Semesters), Graduate Research Fellowship

Bachelor of Science in Statistics
University of California, Berkeley | Berkeley, CA
Graduated: May 2015 | GPA: 3.7/4.0
Relevant Coursework: Machine Learning, Statistical Inference, Linear Algebra, Probability Theory, Database Systems, Algorithms

CERTIFICATIONS

- TensorFlow Developer Certificate - Google (2023)
- AWS Certified Machine Learning - Specialty (2022)
- Professional Data Scientist - DataCamp (2021)
- Deep Learning Specialization - Coursera (Andrew Ng) (2020)
- Google Cloud Professional Data Engineer (2022)

PROJECTS

Customer Lifetime Value Prediction | Python, XGBoost, AWS
January 2023 - March 2023
- Built predictive model to estimate customer lifetime value for e-commerce platform
- Achieved 88% accuracy using gradient boosting and feature engineering
- Deployed model as REST API using FastAPI and Docker
- GitHub: https://github.com/sarahanderson-ml/clv-prediction
- Demo: https://clv-predictor.herokuapp.com

Real-time Fraud Detection System | Python, TensorFlow, Kafka
September 2022 - December 2022
- Developed deep learning model for credit card fraud detection with 96% precision
- Implemented real-time streaming pipeline using Apache Kafka
- Reduced false positives by 45% compared to rule-based system
- Technologies: Python, TensorFlow, Kafka, Redis, PostgreSQL
- GitHub: https://github.com/sarahanderson-ml/fraud-detection

Medical Image Classification | PyTorch, CNN
March 2022 - May 2022
- Created CNN model for classifying chest X-rays (pneumonia detection) with 93% accuracy
- Used transfer learning with ResNet50 and data augmentation techniques
- Implemented grad-CAM for model interpretability
- Dataset: NIH Chest X-ray Dataset (100K+ images)
- GitHub: https://github.com/sarahanderson-ml/medical-imaging

PUBLICATIONS

Anderson, S., Chen, L., & Kumar, R. (2023). "Hybrid Deep Learning Approach for Time Series Forecasting in Financial Markets." Journal of Machine Learning Research, 24(5), 1-25.
DOI: 10.5555/jmlr.2023.24.5.1234

Anderson, S. & Martinez, J. (2022). "Explainable AI in Healthcare: A Case Study on Medical Diagnosis." International Conference on Artificial Intelligence in Medicine (AIME 2022).
URL: https://arxiv.org/abs/2022.12345

Anderson, S. (2021). "Best Practices for Production Machine Learning Systems." Medium Blog.
URL: https://medium.com/@sarahanderson/ml-production-best-practices

AWARDS & ACHIEVEMENTS

- Kaggle Competition Winner - "House Prices Prediction Challenge" (Top 1% - 2023)
- Data Science Excellence Award - TechVision AI (2022)
- Best Research Paper Award - University of Washington Data Science Symposium (2017)
- Hackathon Winner - Seattle AI Hackathon (2021)

OPEN SOURCE CONTRIBUTIONS

- Scikit-learn: Contributed bug fixes and documentation improvements (2022-2023)
- TensorFlow: Added feature for custom loss functions (2021)
- Pandas: Fixed data parsing issues in CSV reader (2020)

PROFESSIONAL MEMBERSHIPS

- Association for Computing Machinery (ACM) - Member since 2019
- Institute of Electrical and Electronics Engineers (IEEE) - Member since 2018
- Women in Data Science (WiDS) - Active Member and Speaker

VOLUNTEER EXPERIENCE

Data Science Mentor
Code2040 | Remote
January 2021 - Present
- Mentor underrepresented minorities in tech pursuing data science careers
- Conduct monthly workshops on Python, machine learning, and career guidance
- Helped 15+ mentees land data science internships and jobs

Guest Lecturer
University of Washington | Seattle, WA
September 2022 - Present
- Deliver guest lectures on "Real-world Machine Learning Applications" to graduate students
- Share industry insights and best practices for ML in production

LANGUAGES

- English (Native)
- Spanish (Fluent)
- Mandarin Chinese (Conversational)

HOBBIES & INTERESTS

- Contributing to Kaggle competitions (Kaggle Expert - 3 Gold Medals, 5 Silver Medals)
- Technical blogging on Medium (5K+ followers)
- Rock climbing and hiking
- Photography and videography
- Playing chess

ADDITIONAL INFORMATION

Notice Period: 2 months
Work Authorization: US Citizen
Willing to Relocate: Yes
Preferred Work Mode: Hybrid or Remote
Expected Salary Range: $140,000 - $170,000

REFERENCES

Available upon request

Last Updated: January 2024"""
chain = template | model | parser
result = chain.invoke({"resume_text": resume})
print(result)