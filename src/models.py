from datetime import datetime, date, time
from typing import List, Optional
from sqlalchemy import String, Integer, Date, Time, Text, ForeignKey, Column, Index
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

class Base(DeclarativeBase):
    pass

class Department(Base):
    __tablename__ = "departments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100), unique=True, nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Relationships
    doctors: Mapped[List["Doctor"]] = relationship("Doctor", back_populates="department", cascade="all, delete-orphan")

    def __repr__(self) -> str:
        return f"<Department(name={self.name})>"


class Doctor(Base):
    __tablename__ = "doctors"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    first_name: Mapped[str] = mapped_column(String(50), nullable=False)
    last_name: Mapped[str] = mapped_column(String(50), nullable=False)
    department_id: Mapped[int] = mapped_column(Integer, ForeignKey("departments.id"), nullable=False)
    email: Mapped[str] = mapped_column(String(120), unique=True, nullable=False)
    phone: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    specialization: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)

    # Relationships
    department: Mapped["Department"] = relationship("Department", back_populates="doctors")
    appointments: Mapped[List["Appointment"]] = relationship("Appointment", back_populates="doctor")

    def __repr__(self) -> str:
        return f"<Doctor(name={self.first_name} {self.last_name}, specialization={self.specialization})>"


class Disease(Base):
    __tablename__ = "diseases"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    icd_code: Mapped[str] = mapped_column(String(10), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(150), unique=True, nullable=False)
    category: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)

    # Relationships
    appointments: Mapped[List["Appointment"]] = relationship("Appointment", back_populates="disease")

    def __repr__(self) -> str:
        return f"<Disease(code={self.icd_code}, name={self.name})>"


class Patient(Base):
    __tablename__ = "patients"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    first_name: Mapped[str] = mapped_column(String(50), nullable=False)
    last_name: Mapped[str] = mapped_column(String(50), nullable=False)
    date_of_birth: Mapped[date] = mapped_column(Date, nullable=False)
    gender: Mapped[str] = mapped_column(String(15), nullable=False)
    email: Mapped[str] = mapped_column(String(120), unique=True, nullable=False)
    phone: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    address: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Relationships
    appointments: Mapped[List["Appointment"]] = relationship("Appointment", back_populates="patient")

    def __repr__(self) -> str:
        return f"<Patient(name={self.first_name} {self.last_name}, DOB={self.date_of_birth})>"


class Appointment(Base):
    __tablename__ = "appointments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    patient_id: Mapped[int] = mapped_column(Integer, ForeignKey("patients.id"), nullable=False)
    doctor_id: Mapped[int] = mapped_column(Integer, ForeignKey("doctors.id"), nullable=False)
    disease_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("diseases.id"), nullable=True)
    booking_date: Mapped[date] = mapped_column(Date, nullable=False)
    appointment_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    appointment_time: Mapped[time] = mapped_column(Time, nullable=False)
    visit_start_time: Mapped[Optional[time]] = mapped_column(Time, nullable=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False)  # Completed, Cancelled, No-show
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Relationships
    patient: Mapped["Patient"] = relationship("Patient", back_populates="appointments")
    doctor: Mapped["Doctor"] = relationship("Doctor", back_populates="appointments")
    disease: Mapped[Optional["Disease"]] = relationship("Disease", back_populates="appointments")

    def __repr__(self) -> str:
        return f"<Appointment(id={self.id}, date={self.appointment_date}, status={self.status})>"

# Multi-column or additional index declarations if needed
# index for query speed when doing group-by or filtering
Index('idx_appointments_lookup', Appointment.appointment_date, Appointment.status)
Index('idx_doctors_dept', Doctor.department_id)
