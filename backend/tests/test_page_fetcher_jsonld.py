"""Tests for JobPosting JSON-LD extraction and junk email filtering."""

from agents.serach_agent.page_fetcher import extract_public_page_info


def test_extract_public_page_info_parses_jobposting_jsonld_and_filters_junk_emails():
    html = """
    <html>
      <head>
        <title>Customer Support Specialist - Acme Health</title>
        <script type="application/ld+json">
          {
            "@context": "https://schema.org",
            "@type": "JobPosting",
            "title": "Customer Support Specialist",
            "jobLocationType": "TELECOMMUTE",
            "hiringOrganization": {
              "@type": "Organization",
              "name": "Acme Health",
              "sameAs": "https://acmehealth.example"
            },
            "jobLocation": {
              "@type": "Place",
              "address": {
                "@type": "PostalAddress",
                "addressCountry": "US"
              }
            }
          }
        </script>
      </head>
      <body>
        <a href="mailto:noreply@acmehealth.example">No Reply</a>
        <a href="mailto:careers@acmehealth.example">Careers</a>
        <p>Join Acme Health! Contact careers@acmehealth.example or ignore test@example.com.</p>
      </body>
    </html>
    """
    info = extract_public_page_info(html, "https://boards.greenhouse.io/acme/jobs/1")
    assert info["job_posting"]["title"] == "Customer Support Specialist"
    assert info["job_posting"]["company_name"] == "Acme Health"
    assert info["job_posting"]["company_website"] == "https://acmehealth.example"
    assert info["job_posting"]["country"] == "US"
    assert info["work_type_hint"] == "remote"
    assert info["emails"] == "careers@acmehealth.example"
