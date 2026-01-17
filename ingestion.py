"""
Document ingestion module for parsing various document types.

This module provides functionality to parse different document formats
and extract structured metadata. Currently supports:
- Email files (.txt with email format)
- Can be extended for PDF, DOCX, Markdown, etc.
"""

import re
from pathlib import Path
from typing import Dict, List, Optional, Union
from dataclasses import dataclass
from abc import ABC, abstractmethod


@dataclass
class DocumentMetadata:
    """Base structured metadata for a document."""
    doc_id: str
    doc_type: str
    content: str
    metadata: Dict[str, any]


@dataclass
class EmailMetadata:
    """Structured metadata for an email (extends DocumentMetadata concept)."""
    email_id: str
    subject: str
    sender: str
    receivers: List[str]
    body: str
    
    def to_document_metadata(self) -> DocumentMetadata:
        """Convert to generic DocumentMetadata format."""
        return DocumentMetadata(
            doc_id=self.email_id,
            doc_type="email",
            content=self.body,
            metadata={
                "subject": self.subject,
                "sender": self.sender,
                "receivers": self.receivers
            }
        )


def parse_email_file(file_path: Path) -> EmailMetadata:
    """
    Parse a single email file and extract structured information.
    
    Args:
        file_path: Path to the email file
        
    Returns:
        EmailMetadata object containing parsed email information
        
    Raises:
        ValueError: If email format is invalid
    """
    content = file_path.read_text(encoding='utf-8')
    lines = content.split('\n')
    
    # Extract email_id from filename (e.g., email_001.txt -> email_001)
    email_id = file_path.stem
    
    # Parse subject
    subject = ""
    if lines and lines[0].startswith("Subject:"):
        subject = lines[0].replace("Subject:", "").strip()
    else:
        raise ValueError(f"Invalid email format: missing Subject in {file_path}")
    
    # Find From and To lines
    sender = ""
    receivers = []
    body_start_idx = None
    
    for i, line in enumerate(lines[1:], start=1):
        if line.startswith("From:"):
            # Extract sender (format: "Name <email@domain.com>" or just "email@domain.com")
            sender_text = line.replace("From:", "").strip()
            sender = sender_text
        elif line.startswith("To:"):
            # Extract receiver(s) - could be comma-separated
            to_text = line.replace("To:", "").strip()
            # Split by comma and clean up
            receivers = [r.strip() for r in to_text.split(',')]
        elif line.strip() == "" and sender and receivers:
            # Empty line after headers marks start of body
            body_start_idx = i + 1
            break
    
    if not sender:
        raise ValueError(f"Invalid email format: missing From in {file_path}")
    if not receivers:
        raise ValueError(f"Invalid email format: missing To in {file_path}")
    if body_start_idx is None:
        raise ValueError(f"Invalid email format: missing body separator in {file_path}")
    
    # Extract body (everything after the empty line)
    body_lines = lines[body_start_idx:]
    body = '\n'.join(body_lines).strip()
    
    return EmailMetadata(
        email_id=email_id,
        subject=subject,
        sender=sender,
        receivers=receivers,
        body=body
    )


def ingest_emails(emails_dir: Path) -> List[EmailMetadata]:
    """
    Ingest all email files from a directory.
    
    Args:
        emails_dir: Path to directory containing email files
        
    Returns:
        List of EmailMetadata objects for all successfully parsed emails
    """
    emails = []
    email_files = sorted(emails_dir.glob("email_*.txt"))
    
    for email_file in email_files:
        try:
            email_metadata = parse_email_file(email_file)
            emails.append(email_metadata)
        except Exception as e:
            print(f"Warning: Failed to parse {email_file}: {e}")
            continue
    
    return emails


class DocumentParser(ABC):
    """Abstract base class for document parsers."""
    
    @abstractmethod
    def can_parse(self, file_path: Path) -> bool:
        """Check if this parser can handle the given file."""
        pass
    
    @abstractmethod
    def parse(self, file_path: Path) -> DocumentMetadata:
        """Parse a document file and return metadata."""
        pass


class EmailParser(DocumentParser):
    """Parser for email files."""
    
    def can_parse(self, file_path: Path) -> bool:
        """Check if file is an email (by extension and pattern)."""
        return file_path.suffix == '.txt' and file_path.stem.startswith('email_')
    
    def parse(self, file_path: Path) -> DocumentMetadata:
        """Parse email file and return DocumentMetadata."""
        email_meta = parse_email_file(file_path)
        return email_meta.to_document_metadata()


def ingest_documents(
    docs_dir: Path,
    file_pattern: str = "*.txt",
    parser: Optional[DocumentParser] = None
) -> List[DocumentMetadata]:
    """
    Ingest documents from a directory with support for multiple file types.
    
    This function provides a flexible way to ingest different document types.
    Currently supports emails, but can be extended for PDF, DOCX, Markdown, etc.
    
    Args:
        docs_dir: Path to directory containing document files
        file_pattern: Glob pattern to match files (default: "*.txt")
        parser: Optional DocumentParser instance. If None, uses EmailParser for .txt files
        
    Returns:
        List of DocumentMetadata objects for all successfully parsed documents
    """
    if parser is None:
        parser = EmailParser()
    
    documents = []
    doc_files = sorted(docs_dir.glob(file_pattern))
    
    for doc_file in doc_files:
        if not parser.can_parse(doc_file):
            continue
        
        try:
            doc_metadata = parser.parse(doc_file)
            documents.append(doc_metadata)
        except Exception as e:
            print(f"Warning: Failed to parse {doc_file}: {e}")
            continue
    
    return documents


# For backward compatibility, ingest_emails still works
# But we can now also use ingest_documents for extensibility
