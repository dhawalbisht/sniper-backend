





import asyncio
import json
import csv
import re
import random
import datetime
import logging
import sys
import os
from typing import List, Dict, Any
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain_openai import ChatOpenAI
from browser_use import Agent, Controller, BrowserSession
from langchain_google_genai import ChatGoogleGenerativeAI
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import uvicorn
import uuid

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Browser session configuration
profile = BrowserSession(
    executable_path='C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    user_data_dir='D:\\Projects\\chrome-profile-copy',
)

# Load environment variables
load_dotenv()

# Define output model for leads
class Lead(BaseModel):
    name: str
    website: str
    email: str = ""
    phone: str = ""
    location: str = ""
    services: str = ""
    category: str
    priority: str = "LOW"  # Added priority field with default value

class Leads(BaseModel):
    leads: List[Lead]

class LeadRequest(BaseModel):
    prompt: str
    max_leads: int = 100

# Initialize controller with output model
controller = Controller(output_model=Leads)

# Initialize LLM for general use
llm = ChatOpenAI(
    model="gpt-4o-mini-mini",
    temperature=0,
    max_tokens=None,
    timeout=60,  # Increased timeout
    max_retries=5,  # Increase retries
)

# Initialize LLM for relevance scoring (using cheaper model for efficiency)
relevance_llm = ChatOpenAI(
    model="gpt-4o-mini-mini",
    temperature=0,
    max_tokens=300,
    timeout=60,
    max_retries=5,
)

# FastAPI setup
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for session management
active_sessions: Dict[str, Dict[str, Any]] = {}

def generate_session_id() -> str:
    """Generate a unique session ID."""
    return f"session_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{random.randint(1000, 9999)}"

def init_csv_file(session_id: str) -> str:
    """Initialize CSV file with headers and return filename."""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"leads_{session_id}_{timestamp}.csv"
    
    # Create output directory if it doesn't exist
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    filepath = output_dir / filename
    
    # Write headers (including priority field)
    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=Lead.model_fields.keys())
        writer.writeheader()
    
    logger.info(f"Initialized CSV file: {filepath}")
    return str(filepath)

def score_lead_relevance(lead: Lead, user_requirements: str) -> str:
    """Score lead relevance against user requirements and return priority."""
    
    # Create relevance scoring prompt with direct string formatting
    relevance_prompt = PromptTemplate(
        input_variables=["lead_info", "user_requirements"],
        template="""You are an expert lead qualification system. Analyze if this lead is relevant to the user's requirements.

USER REQUIREMENTS:
{user_requirements}

LEAD DATA:
{lead_info}

SCORING CRITERIA:
- HIGH PRIORITY: Lead closely matches user requirements (services, location, target audience)
- LOW PRIORITY: Lead doesn't match or only partially matches requirements

Consider:
1. Service alignment with user needs
2. Geographic relevance  
3. Target audience match
4. Business type compatibility
5. Contact information availability (bonus points)

Examples:
- If user wants "web development in New York" and lead offers "web design in NYC" → HIGH
- If user wants "plumbing services in Texas" and lead offers "web development in California" → LOW
- If user wants "marketing agencies" and lead offers "digital marketing services" → HIGH

Respond with ONLY one word: "HIGH" or "LOW"
"""
    )
    
    try:
        # Format lead data as readable string
        lead_info = f"""- Company Name: {lead.name or 'N/A'}
- Services: {lead.services or 'N/A'}
- Location: {lead.location or 'N/A'}
- Website: {lead.website or 'N/A'}
- Contact Info: Email: {lead.email or 'N/A'}, Phone: {lead.phone or 'N/A'}
- Category: {lead.category or 'N/A'}"""
        
        # Create chain and invoke
        chain = relevance_prompt | relevance_llm
        result = chain.invoke({
            "lead_info": lead_info,
            "user_requirements": user_requirements
        })
        
        # Extract priority from response
        priority = result.content.strip().upper() if hasattr(result, 'content') else str(result).strip().upper()
        
        # Debug logging
        logger.info(f"Scoring lead '{lead.name}' - Requirements: '{user_requirements[:50]}...' - Response: '{priority}'")
        
        # Validate response and handle edge cases
        if priority in ["HIGH", "LOW"]:
            return priority
        else:
            logger.warning(f"Unclear priority response: '{priority}' for lead '{lead.name}', defaulting to LOW")
            return "LOW"
            
    except Exception as e:
        logger.error(f"Failed to score lead relevance for '{lead.name}': {e}")
        return "LOW"  # Default to LOW priority on error

def normalize_url(url: str) -> str:
    """Normalize a URL for deduplication by removing protocol and www, and converting to lowercase."""
    if not url:
        return ""
    url = url.lower().strip()
    url = re.sub(r'^(https?://)?(www\.)?', '', url)
    url = url.rstrip('/')
    return url

def normalize_email(email: str) -> str:
    """Normalize an email for deduplication by converting to lowercase."""
    return email.lower().strip() if email else ""

def is_duplicate_lead(lead: Lead, existing_leads: List[Lead]) -> bool:
    """Check if a lead is a duplicate based on email, website, or name."""
    normalized_email = normalize_email(lead.email)
    normalized_website = normalize_url(lead.website)
    normalized_name = lead.name.lower().strip() if lead.name else ""

    for existing in existing_leads:
        existing_email = normalize_email(existing.email)
        existing_website = normalize_url(existing.website)
        existing_name = existing.name.lower().strip() if existing.name else ""

        # Consider a lead a duplicate if any key field matches
        if (
            (normalized_email and normalized_email == existing_email) or
            (normalized_website and normalized_website == existing_website) or
            (normalized_name and normalized_name == existing_name and normalized_name != "")
        ):
            logger.info(f"Duplicate lead detected: {lead.name} (Email: {lead.email}, Website: {lead.website})")
            return True
    return False

def append_leads_to_csv(leads: List[Lead], csv_file: str):
    """Append leads to CSV file immediately with all fields including priority."""
    try:
        with open(csv_file, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=Lead.model_fields.keys())
            lead_dicts = []
            for lead in leads:
                lead_dict = lead.dict()
                # Ensure priority field is included and not empty
                if 'priority' not in lead_dict or not lead_dict['priority']:
                    lead_dict['priority'] = 'LOW'
                    logger.warning(f"Priority missing for lead '{lead_dict['name']}', defaulting to 'LOW'")
                else:
                    logger.debug(f"Writing lead '{lead_dict['name']}' with priority '{lead_dict['priority']}'")
                lead_dicts.append(lead_dict)
            writer.writerows(lead_dicts)
        logger.info("Appended %d leads to %s", len(leads), csv_file)
        return True
    except Exception as e:
        logger.error("Failed to append leads to CSV: %s", e)
        return False

def generate_dorks_from_input(user_input: str) -> dict:
    """Generate Google Dork queries based on user input and save to a JSON file."""
    extraction_prompt = PromptTemplate(
        input_variables=["user_input"],
        template="""You are an intelligent assistant that extracts structured fields from a business description. Correct typos and normalize short forms (e.g., 'web dev' to 'web development', 'moble dev' to 'mobile development') to ensure accurate, professional terms. Include relevant terms based on the client's description.

        Extract the following REQUIRED fields:
        - location (city or region, empty if not specified)
        - services (comma-separated, specific, corrected terms)
        - target_audience (who they want to reach)

        OPTIONAL fields (include if mentioned):
        - company_size
        - budget_indicators

        Input:
        "{user_input}"

        Respond ONLY in strict JSON format with all fields, using empty strings for missing optional fields:
        {{
        "location": "...",
        "services": "...",
        "target_audience": "...",
        "company_size": "",
        "decision-maker title": "",
        "budget_indicators": ""
        }}
        """
    )

    chain_extract = extraction_prompt | llm
    try:
        result = chain_extract.invoke({"user_input": user_input})
        raw = result.content if hasattr(result, 'content') else result
        logger.info("Extraction Output: %s", raw)

        cleaned = re.sub(r"```(?:json)?\s*", "", raw).strip()
        parsed = json.loads(cleaned)
    except Exception as e:
        logger.error("Failed to extract structured details: %s", e)
        return {}

    location = parsed["location"].strip().lower().replace(" ", "_")
    services = parsed["services"].strip()
    target_audience = parsed["target_audience"].strip()
    json_key = f"{location}_{services.replace(' ', '_')}_clients"

    llm_dork = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        max_tokens=None,
        timeout=None,
        max_retries=2,
    )

    dork_prompt = PromptTemplate(
        input_variables=["services", "location", "target_audience"],
        template="""You are an elite OSINT and lead-generation expert specialized in crafting Google Dork queries to uncover direct contact information. Your task is to generate **50 precise Google Dork queries** that uncover **emails, phone numbers, LinkedIn profiles, organizational IDs**, and **business/social presence** across multiple platforms including discussion forums.

### 🎯 Input Parameters:
- **Industry / Services**: {services}
- **Location**: {location}
- **Target Audience**: {target_audience}
- **Company Size**: {company_size}

---

### 🧠 Advanced Strategy:
Focus on platforms and keyword combinations that maximize the exposure of direct contact details, LinkedIn profiles, and organizational identifiers. Your Dorks should prioritize high-value targets and decision makers through sophisticated search patterns:

**Core Contact Patterns:**
- **Email Domains**: `"@gmail.com"` | `"@yahoo.com"` | `"@outlook.com"` | `"@company.com"` | `"@startup.com"`
- **Contact Signals**: `"email"` | `"phone"` | `"contact us"` | `"reach out"` | `intext:"mailto:"` | `intext:"tel:"` | `"linkedin.com/in/"`
- **Document Intelligence**: `filetype:pdf` | `filetype:doc` | `filetype:xls` | `filetype:ppt` | `filetype:txt`
- **Decision Makers**: `"CEO"`, `"CTO"`, `"founder"`, `"VP"`, `"director"`, `"head of"`, `"lead"`, `"manager"`
- **Organizational Intel**: `"employee ID"` | `"staff directory"` | `"org chart"` | `"team member"` | `"department head"`

**Advanced Targeting Modifiers:**
- Use combinations like: `("{{service_1}}" OR "{{service_2}}") "{location}" "contact"`
- Include urgency signals: `"hiring"` | `"looking for"` | `"need help with"` | `"seeking"`
- Target pain points: `"struggling with"` | `"challenges"` | `"problems"` | `"issues"`
- Funding indicators: `"raised funding"` | `"series A"` | `"venture capital"` | `"investor"`

---

### 📌 Target Sources and Example Query Structures:

#### 🔴 **Discussion Forums & Communities**
- site:reddit.com/r/entrepreneur "{target_audience}" "email" OR "linkedin.com/in/"
- site:reddit.com/r/startups ("{services}" OR "looking for") "contact"
- site:reddit.com "{target_audience}" "{location}" "@gmail.com"
- site:quora.com "{target_audience}" ("email" OR "linkedin.com/in/")
- site:quora.com ("hiring" OR "looking for") "{services}" "contact"
- site:stackoverflow.com "{target_audience}" "email" OR "linkedin"
- site:stackexchange.com "{services}" "contact me" OR "@gmail.com"
- site:hackernews.com "{target_audience}" ("email" OR "linkedin")
- site:producthunt.com "{target_audience}" "founder" "email"
- site:indiehackers.com "{target_audience}" "contact" OR "email"  
- site:medium.com "{target_audience}" "linkedin.com/in/" OR "@gmail.com"
- site:dev.to "{target_audience}" ("email" OR "contact")
- site:angel.co "{target_audience}" "{location}" "contact"
- site:crunchbase.com "{target_audience}" "email" OR "phone"
- site:ycombinator.com "{target_audience}" "founder" "email"

#### 🔵 **Professional Networks & Social Media**
- site:linkedin.com/in "{target_audience}" "{location}" ("email" OR "contact")
- site:linkedin.com/company "{target_audience}" intext:"@" "{location}"
- site:linkedin.com "{target_audience}" ("CEO" OR "founder") "{location}"
- site:twitter.com "{target_audience}" "@gmail.com" OR "linkedin.com/in/"
- site:twitter.com "{target_audience}" "{location}" "email"
- site:instagram.com "{target_audience}" "email" OR "contact"
- site:facebook.com/business "{target_audience}" "contact" OR "@gmail.com"
- site:behance.net "{target_audience}" "hire" OR "email"
- site:github.com "{target_audience}" "email" OR "contact"
- site:xing.com "{target_audience}" "{location}" "email"
- site:angellist.com "{target_audience}" "email" OR "contact"

#### 🟢 **Business & Service Directories**
- site:yelp.com "{target_audience}" "{location}" ("phone" OR "email")
- site:yellowpages.com "{target_audience}" "{location}" "contact"
- site:bbb.org "{target_audience}" "{location}" "email" OR "phone"
- site:manta.com "{target_audience}" "{location}" intext:"@"
- site:superpages.com "{target_audience}" "{location}" "phone"
- site:foursquare.com "{target_audience}" "{location}" "contact"
- site:citysearch.com "{target_audience}" "{location}" "email"
- site:hotfrog.com "{target_audience}" "{location}" "contact"
- site:cylex.com "{target_audience}" "email" OR "phone"
- site:brownbook.net "{target_audience}" "contact" OR "email"
- site:sortlist.com "{target_audience}" "{location}" "email"
- site:designrush.com "{target_audience}" "contact" OR "email"
- site:goodfirms.co "{target_audience}" "email" OR "contact"  
- site:clutch.co "{target_audience}" "{location}" intext:"email"
- site:trustpilot.com "{target_audience}" "contact" OR "email"
- site:glassdoor.com "{target_audience}" "email" OR "contact"
- site:indeed.com "{target_audience}" "{location}" "contact"
- site:zoominfo.com "{target_audience}" "email" OR "phone"
- site:leadfeeder.com "{target_audience}" "contact"
- site:apollo.io "{target_audience}" "email" OR "phone"

#### 🟠 **Service Marketplaces & Platforms**
- site:upwork.com "{target_audience}" "email" OR "contact"
- site:freelancer.com "{target_audience}" "contact" OR "@gmail.com"
- site:fiverr.com "{target_audience}" "contact" OR "email"
- site:guru.com "{target_audience}" "email" OR "phone"
- site:peopleperhour.com "{target_audience}" "contact"
- site:thumbtack.com "{target_audience}" "{location}" "contact"
- site:angie.com "{target_audience}" "{location}" "phone"
- site:homeadvisor.com "{target_audience}" "contact" OR "email"
- site:bark.com "{target_audience}" "phone" OR "email"
- site:taskrabbit.com "{target_audience}" "contact" OR "email"

#### 🟣 **Advanced Intelligence Patterns**
- intext:"{target_audience}" intext:"@gmail.com" "{location}"
- intext:"{target_audience}" ("looking for" OR "need help") "email"
- intext:"{target_audience}" "linkedin.com/in/" "{location}"
- ("{target_audience}" OR "hiring") "{location}" filetype:pdf "contact"
- intitle:"contact us" "{target_audience}" "{location}"
- intitle:"staff directory" "{target_audience}" "email" OR "phone"
- intitle:"employee directory" "{target_audience}" "{location}"
- "{target_audience}" "raised funding" "email" OR "linkedin.com/in/"
- "{target_audience}" "series A" OR "venture capital" "contact"
- intext:"phone" "{target_audience}" "{location}" -site:yelp.com
- intext:"email" "{target_audience}" "{location}" -site:linkedin.com
- "{target_audience}" "contact information" "{location}" filetype:doc
- "{target_audience}" "organizational chart" filetype:pdf
- "{target_audience}" intext:"mailto:" "{location}"
- "{target_audience}" intext:"tel:" OR intext:"phone:" "{location}"
- allintitle:"{target_audience}" "contact" "{location}"
- allintext:"{target_audience}" "@gmail.com" OR "@company.com"
- inurl:"{target_audience}" "contact" OR "email" site:.org
- "{target_audience}" "reach out" OR "get in touch" "{location}"
- "{target_audience}" ("CEO" OR "founder") "email" "{location}"
- intitle:"{target_audience}" ("problems" OR "challenges") "contact"
- "{target_audience}" "team member" OR "staff" "linkedin.com/in/" 
- "{target_audience}" "{location}" filetype:xls "email" OR "phone"
- inurl:about "{target_audience}" "email" OR "linkedin.com/in/"
- "{target_audience}" "struggling with" OR "issues" "contact"
- "{target_audience}" "hiring" OR "looking for" "{location}" "email"
- site:.edu "{target_audience}" "email" OR "contact"
- site:.gov "{target_audience}" "{location}" "contact" OR "email"

---

### 📋 Final Output Requirements:
- **Exactly 50 Google Dork queries**
- Include at least:
  - 10 from **business/service directories**  
  - 10 from **discussion forums & communities**
  - 20 from **professional networks & social media**
  - 5 from **service marketplaces & platforms**
  - 5 from **advanced intelligence patterns**
- Each query must be **under 120 characters**
- **Plain text output only** — no numbering, no comments, no explanations
- **CRITICAL**: Use `{target_audience}` instead of individual service terms for broader, more effective targeting
- **Priority is uncovering LinkedIn profiles, email addresses, organizational IDs, and phone numbers**
- **Target decision makers**: Focus on CEOs, founders, VPs, directors, heads of departments
- **Include pain points and urgency signals**: "looking for", "need help", "hiring", "struggling with"
- **Filter out noise** with exclusions like: -site:pinterest.com -"template" -"example" -"sample"

---

### 🎯 Strategic Targeting Notes:
- **{target_audience}** should capture the WHO (e.g., "tech startups", "D2C brands", "SaaS founders")
- **{services}** can supplement specific service needs when necessary
- **{location}** helps geo-target for local/regional opportunities
- **{company_size}** adds context for enterprise vs startup targeting

### ✅ Sample Output Format (Plain Text Only):
site:linkedin.com/in "tech startups" "San Francisco" "email"
site:reddit.com/r/entrepreneur "SaaS founders" "linkedin.com/in/"
site:yelp.com "D2C brands" "contact us" "Los Angeles"
intext:"tech startups" "looking for" "email"
"SaaS founders" "raised funding" "linkedin.com/in/"
site:crunchbase.com "D2C brands" "email" OR "phone"
intitle:"staff directory" "tech startups" "email"
        """
    )

    chain_dork = dork_prompt | llm_dork
    try:
        result = chain_dork.invoke({
            "services": services,
            "location": location.replace("_", " "),
            "target_audience": target_audience,
            "company_size": "",
            "budget_indicators": "",
            "decision-maker title": ""
        })
        dorks_text = result.content if hasattr(result, 'content') else result
        dork_list = [line.lstrip("-• ").strip() for line in dorks_text.strip().split("\n") if line.strip()]

        output_dict = {
            "created_at": datetime.datetime.now().isoformat(),
            "dorks": {json_key: dork_list}
        }

        # Save dorks to file
        output_dir = Path("output")
        output_dir.mkdir(exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = output_dir / f"generated_dorks_{timestamp}.json"
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(output_dict, f, indent=2)
        logger.info("Dorks saved with timestamp in %s", filepath)
        for i, dork in enumerate(dork_list, 1):
            print(f"{i:02d}. {dork}")

        return output_dict
    except Exception as e:
        logger.error("Failed to generate dorks: %s", e)
        return {}

def normalize_lead(lead_data: dict, category: str, priority: str = "LOW") -> Lead:
    """Normalize raw lead data into a Lead model with priority."""
    return Lead(
        name=lead_data.get("name", "") or lead_data.get("company_name", "") or "",
        website=lead_data.get("website", "") or lead_data.get("url", "") or "",
        email=lead_data.get("email", "") or "",
        phone=lead_data.get("phone", "") or lead_data.get("contact_number", "") or "",
        location=lead_data.get("location", "") or "",
        services=", ".join(lead_data.get("services", [])) if isinstance(lead_data.get("services"), list) else lead_data.get("services", ""),
        category=category,
        priority=priority  # Use provided priority instead of default
    )

def extract_leads_from_history(history, category: str, user_requirements: str = "") -> List[Lead]:
    """Extract leads from browser history and score them for relevance."""
    raw_leads = []
    for content in history.extracted_content():
        logger.debug("Extracted content: %s", content)
        try:
            data = json.loads(content)
            if isinstance(data, dict) and "leads" in data:
                for item in data.get("leads", []):
                    raw_leads.append(item)
            elif isinstance(data, dict):
                raw_leads.append(data)
            elif isinstance(data, list):
                for item in data:
                    raw_leads.append(item)
        except json.JSONDecodeError:
            continue
    
    # Convert raw leads to Lead objects and score them
    scored_leads = []
    for lead_data in raw_leads:
        # Create lead with default priority first
        lead = normalize_lead(lead_data, category, "LOW")
        
        # Score the lead if user requirements are provided
        if user_requirements:
            try:
                priority = score_lead_relevance(lead, user_requirements)
                lead.priority = priority
                logger.info(f"Scored lead '{lead.name}' as {priority} priority")
            except Exception as e:
                logger.error(f"Failed to score lead {lead.name}: {e}")
                lead.priority = "LOW"
        
        scored_leads.append(lead)
    
    logger.info("Total leads extracted from history: %d", len(scored_leads))
    return scored_leads

# Task template for scraping
task_template = """
Your objective is to comprehensively scrape company leads for the {category} industry using:
{dork}

INSTRUCTIONS:
1. Perform Google search using the provided dork
2. If CAPTCHA appears try to solve it:
   - Describe it in detail
   - Note the URL where it appeared
   - Skip this dork entirely (don't proceed to next pages)
3. Extraction process (don't visit links, extract from available data):
   a. On the current page:
      - Extract ALL available leads without skipping any
      - Continue scraping until no more leads are detectable
   b. Only after completely scraping current page:
      - Move to next page if available (max 2 pages total)
      - Repeat the exhaustive extraction process
4. For each result extract these details (if available):
   - Company name (from title, snippet, or visible text)
   - Website URL (primary link or profile links)
   - All visible contact information:
     * Email addresses
     * Phone numbers
   - Physical location (any address or geographic reference)
   - Services/products offered (inferred from context)
   - Category: "{category}" (as provided)
   - Page number where lead was found (1 or 2)

DATA QUALITY REQUIREMENTS:
- Extract ALL available data points from each lead
- Never skip a lead unless completely empty/no data
- Include partial leads (mark missing fields as "N/A")
- For contacts: extract ALL found emails/phones
- Verify URLs are clickable/complete

OUTPUT FORMAT:
Return structured JSON with:
- "search_dork": the dork used
- "category": the provided category
- "page_count": number of pages scraped (0 if CAPTCHA)
- "leads": array of all found leads
- "captcha_encountered": boolean (true if blocked)
- "captcha_details": description if encountered

Return ALL valid data, prioritizing completeness over perfection. Only skip"""

def process_dork""""""

