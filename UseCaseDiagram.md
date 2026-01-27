# Use Case Diagram for the Face Recognition System

This document outlines the use case diagram for the facial recognition-based examination attendance system. The diagram is generated based on the software requirements specification documents provided.

## Actors

The primary actors interacting with the system are:

*   **Candidate (User)**: The student or individual who registers, enrolls their facial data, and undergoes verification.
*   **Admin (Staff)**: The system administrator or staff member responsible for managing candidates and handling security alerts.

## Use Case Diagram

The following diagram illustrates the interactions between the actors and the main use cases of the system.

```mermaid
graph TD
    actor Candidate
    actor Admin

    subgraph "Facial Recognition System"
        usecase "Sign-up" as UC1
        usecase "Login" as UC2
        usecase "Complete Enrollment" as UC3
        usecase "Real-Time Face Verification" as UC4
        usecase "Handle Security Alerts" as UC5
        usecase "Manage Candidates" as UC6
    end

    Candidate --|> UC1
    Candidate --|> UC2
    Candidate --|> UC3
    Candidate --|> UC4

    Admin --|> UC2
    Admin --|> UC5
    Admin --|> UC6

    UC3 ..> UC2 : <<include>>
    UC4 ..> UC3 : <<include>>
    UC5 ..> UC4 : <<extend>>
    UC6 ..> UC2 : <<include>>
```

## Use Case Descriptions

Here is a brief description of each use case identified from the requirements:

1.  **Sign-up (UC1)**
    *   **Actor**: Candidate
    *   **Description**: A new candidate creates an account by providing credentials like email, phone, username, and password. The system validates the information and registers the user.

2.  **Login (UC2)**
    *   **Actors**: Candidate, Admin
    *   **Description**: An existing user (Candidate or Admin) logs into the system using their credentials. This is a prerequisite for most other actions in the system.

3.  **Complete Enrollment (UC3)**
    *   **Actor**: Candidate
    *   **Description**: After logging in, the candidate completes their profile by filling in personal and academic details and providing facial data for enrollment. The system captures facial embeddings and stores them securely.
    *   **Relationship**: This use case `<<includes>>` the **Login** use case, as a user must be logged in to perform it.

4.  **Real-Time Face Verification (UC4)**
    *   **Actor**: Candidate
    *   **Description**: The system verifies the candidate's identity in real-time by capturing a live camera feed, extracting facial features, and comparing them against the enrolled database.
    *   **Relationship**: This use case `<<includes>>` the **Complete Enrollment** use case, as a candidate must be fully enrolled to be verified.

5.  **Handle Security Alerts (UC5)**
    *   **Actor**: Admin
    *   **Description**: If the **Real-Time Face Verification** fails or an unauthorized person is detected, the system generates a security alert. The Admin reviews the alert, views candidate details, and takes appropriate action (e.g., manual verification, deny entry).
    *   **Relationship**: This use case `<<extends>>` the **Real-Time Face Verification** use case. It is triggered only under specific conditions (i.e., verification failure).

6.  **Manage Candidates (UC6)**
    *   **Actor**: Admin
    *   **Description**: The Admin can search for, view, and manage the profiles of all enrolled candidates. This includes updating their status and viewing their verification history.
    *   **Relationship**: This use case `<<includes>>` the **Login** use case, as the Admin must be logged in to manage candidates.
